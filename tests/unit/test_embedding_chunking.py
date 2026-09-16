from types import SimpleNamespace

import numpy as np
import pytest

from app.services import embedding_service as embedding_module
from app.services.embedding_service import EmbeddingService

DIM = 4


def _paper(paper_id: int):
    return SimpleNamespace(
        id=paper_id,
        arxiv_id=f"2401.{paper_id:05d}",
        title=f"Title {paper_id}",
        abstract=f"Abstract {paper_id}",
        doi=None,
        journal_ref=None,
        raw_metadata={"authors": ["Jane Doe"], "primary_category": "cs.AI"},
    )


class FakePaperRepository:
    def __init__(self, papers, pending_ids=None):
        self._papers = papers
        self._pending = set(pending_ids if pending_ids is not None else [p.id for p in papers])
        self.trained: list[int] = []
        self.commits = 0
        self.load_batches: list[int] = []

    async def get_pending_ids(self):
        return sorted(self._pending)

    async def get_by_ids(self, paper_ids):
        self.load_batches.append(len(paper_ids))
        wanted = set(paper_ids)
        return [p for p in self._papers if p.id in wanted]

    async def mark_trained(self, paper_id):
        self.trained.append(paper_id)
        self._pending.discard(paper_id)

    async def commit(self):
        self.commits += 1


class FakeLLMProvider:
    def __init__(self):
        self.batch_sizes: list[int] = []

    async def embed(self, texts):
        self.batch_sizes.append(len(texts))
        # Distinct values per text so a mis-sliced buffer would be detectable.
        return [[float(i)] * DIM for i, _ in enumerate(texts)]

    async def chat(self, system_prompt, user_prompt):
        raise NotImplementedError


class FakeVectorStore:
    def __init__(self):
        self.upserted: list[tuple[int, list]] = []

    async def upsert(self, paper_id, arxiv_id, embedding, metadata):
        # Copy: the caller hands us a view into a buffer it will overwrite.
        self.upserted.append((paper_id, np.asarray(embedding).copy()))

    async def query(self, embedding, top_k):
        raise NotImplementedError

    async def delete_by_ids(self, paper_ids):
        return len(paper_ids)

    async def delete_all(self):
        raise NotImplementedError


@pytest.fixture
def small_chunks(monkeypatch):
    monkeypatch.setattr(
        embedding_module,
        "settings",
        SimpleNamespace(embedding_chunk_size=2, embedding_dim=DIM),
    )


async def test_papers_are_embedded_in_chunks(small_chunks):
    papers = [_paper(i) for i in range(1, 6)]
    repo, llm, store = FakePaperRepository(papers), FakeLLMProvider(), FakeVectorStore()

    result = await EmbeddingService(repo, llm, store).run()

    # 5 papers at chunk_size 2 → 2 + 2 + 1
    assert llm.batch_sizes == [2, 2, 1]
    assert result == {"removed": 5, "upserted": 5}
    assert repo.trained == [1, 2, 3, 4, 5]
    assert repo.commits == 3


async def test_rows_are_loaded_one_chunk_at_a_time(small_chunks):
    """Only ids are fetched upfront; the rows themselves are loaded per chunk
    so a large backlog never becomes a large resident list."""
    papers = [_paper(i) for i in range(1, 6)]
    repo, llm, store = FakePaperRepository(papers), FakeLLMProvider(), FakeVectorStore()

    await EmbeddingService(repo, llm, store).run()

    assert repo.load_batches == [2, 2, 1]


async def test_reused_buffer_does_not_corrupt_earlier_vectors(small_chunks):
    """The buffer is overwritten each chunk, so every vector must be read
    before the next chunk lands — a leaked view would show the last chunk's
    values everywhere."""
    papers = [_paper(i) for i in range(1, 6)]
    repo, llm, store = FakePaperRepository(papers), FakeLLMProvider(), FakeVectorStore()

    await EmbeddingService(repo, llm, store).run()

    stored = dict(store.upserted)
    # FakeLLMProvider returns index-within-chunk, so chunks [2,2,1] give 0,1,0,1,0.
    assert [stored[i][0] for i in range(1, 6)] == [0.0, 1.0, 0.0, 1.0, 0.0]
    assert all(v.dtype == np.float32 for v in stored.values())


async def test_empty_queue_returns_zeroes(small_chunks):
    repo, llm, store = FakePaperRepository([]), FakeLLMProvider(), FakeVectorStore()

    result = await EmbeddingService(repo, llm, store).run()

    assert result == {"removed": 0, "upserted": 0}
    assert llm.batch_sizes == []
    assert repo.load_batches == []


async def test_only_pending_rows_are_processed(small_chunks):
    """Rows already at DONE stay untouched — the queue is the whole contract,
    so a run that died mid-way resumes without redoing finished work."""
    papers = [_paper(i) for i in range(1, 6)]
    repo = FakePaperRepository(papers, pending_ids={2, 5})
    llm, store = FakeLLMProvider(), FakeVectorStore()

    result = await EmbeddingService(repo, llm, store).run()

    assert result == {"removed": 2, "upserted": 2}
    assert sorted(repo.trained) == [2, 5]
    assert [pid for pid, _ in store.upserted] == [2, 5]

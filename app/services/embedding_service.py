import logging
import time

import numpy as np
from tqdm import tqdm

from app.config import get_settings
from app.llm.base import LLMProvider
from app.models import Paper
from app.repositories.paper_repository import PaperRepository
from app.vectorstore.base import VectorStore

logger = logging.getLogger(__name__)
settings = get_settings()


class EmbeddingService:

    def __init__(self, paper_repository: PaperRepository, llm_provider: LLMProvider, vector_store: VectorStore) -> None:
        self._papers = paper_repository
        self._llm = llm_provider
        self._vector_store = vector_store

    async def run(self) -> dict:
        started = time.monotonic()
        pending_ids = await self._papers.get_pending_ids()
        logger.info("phase 2 (embedding) start: %d paper(s) pending", len(pending_ids))

        if not pending_ids:
            return self._finish(started, removed=0, upserted=0, chunks=0)

        chunk_size = settings.embedding_chunk_size
        buffer = np.empty((chunk_size, settings.embedding_dim), dtype=np.float32)

        removed = 0
        upserted = 0
        chunks = 0
        progress = tqdm(total=len(pending_ids), desc="phase 2 embedding", unit="paper", leave=False)
        try:
            for start in range(0, len(pending_ids), chunk_size):
                chunk_ids = pending_ids[start : start + chunk_size]
                # Loaded per chunk and released after it, so the abstracts of a
                # 10k backlog are never all resident at once.
                papers = await self._papers.get_by_ids(chunk_ids)
                if not papers:
                    continue

                removed += await self._vector_store.delete_by_ids([p.id for p in papers])
                vectors = await self._llm.embed([f"{p.title}: {p.abstract}" for p in papers])

                # Fill the reused buffer; view is a slice of it, never a copy.
                view = buffer[: len(papers)]
                view[:] = vectors

                for paper, vector in zip(papers, view):
                    await self._vector_store.upsert(
                        paper.id, paper.arxiv_id, vector, self._build_metadata(paper)
                    )
                    await self._papers.mark_trained(paper.id)

                await self._papers.commit()
                upserted += len(papers)
                chunks += 1
                progress.update(len(chunk_ids))
        finally:
            progress.close()

        return self._finish(started, removed=removed, upserted=upserted, chunks=chunks)

    @staticmethod
    def _finish(started: float, removed: int, upserted: int, chunks: int) -> dict:
        logger.info(
            "phase 2 (embedding) end in %.2fs — summary: removed=%d upserted=%d chunks=%d",
            time.monotonic() - started,
            removed,
            upserted,
            chunks,
        )
        return {"removed": removed, "upserted": upserted}

    @staticmethod
    def _build_metadata(paper: Paper) -> dict:

        return {
            "title": paper.title,
            "authors": ", ".join(paper.raw_metadata.get("authors", [])),
            "primary_category": paper.raw_metadata.get("primary_category") or "",
            "doi": paper.doi or "",
            "journal_ref": paper.journal_ref or "",
            "link": f"https://arxiv.org/abs/{paper.arxiv_id}",
        }

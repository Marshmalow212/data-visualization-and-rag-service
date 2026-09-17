from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.adapters.arxiv_adapter import ArxivAdapter
from app.core.db.base import Base
from app.models import Author, Category, Paper, TrainedStatus, paper_authors, paper_categories
from app.repositories.paper_repository import PaperRepository
from app.services.ingestion_service import IngestionService


async def _mark_trained(session, paper_id: int) -> None:
    """Stand in for a successful phase 2, so the next run's status transition
    is observable."""
    await PaperRepository(session).mark_trained(paper_id)
    await session.commit()


async def _pending_ids(session) -> list[int]:
    """The queue phase 2 would drain — the only handoff between the phases."""
    return await PaperRepository(session).get_pending_ids()

FIXTURE = (Path(__file__).parent.parent / "unit" / "fixtures" / "sample_feed.xml").read_text()


class FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text


def fake_adapter(feed: str = FIXTURE) -> ArxivAdapter:
    """Real ArxivAdapter whose http.get always returns the fixture page, then
    an empty page to end pagination — exercises IngestionService without
    network or pgvector (sqlite has no vector type, so this test only creates
    the relational tables)."""
    calls = 0

    async def fake_get(url: str, **kwargs) -> FakeResponse:
        nonlocal calls
        calls += 1
        if calls > 1:
            return FakeResponse("<feed xmlns='http://www.w3.org/2005/Atom'></feed>")
        return FakeResponse(feed)

    return ArxivAdapter(throttle_seconds=0, http_get=fake_get)


@pytest.fixture
async def sqlite_session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(
            Base.metadata.create_all,
            tables=[Paper.__table__, Author.__table__, Category.__table__, paper_authors, paper_categories],
        )
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as session:
        yield session
    await engine.dispose()


async def test_ingestion_upserts_papers_idempotently(sqlite_session):
    service = IngestionService(sqlite_session, fake_adapter())

    first = await service.run(categories=["cs.AI"], start=0, max_results=10, total=10)
    assert first["fetched"] == 1
    assert first["upserted"] == 1
    assert first["flagged_for_embedding"] == 1

    result = await sqlite_session.execute(select(Paper))
    papers = result.scalars().all()
    assert len(papers) == 1
    assert papers[0].arxiv_id == "2101.00001"
    # Committing PENDING is the whole handoff to phase 2.
    assert papers[0].trained_status == TrainedStatus.PENDING
    assert papers[0].trained_at is None
    assert await _pending_ids(sqlite_session) == [papers[0].id]

    # Re-running with unchanged metadata still writes the row, but must not
    # put it back on the queue.
    await _mark_trained(sqlite_session, papers[0].id)
    service_2 = IngestionService(sqlite_session, fake_adapter())
    second = await service_2.run(categories=["cs.AI"], start=0, max_results=10, total=10)
    assert second["upserted"] == 1
    assert second["flagged_for_embedding"] == 0
    assert await _pending_ids(sqlite_session) == []

    result = await sqlite_session.execute(select(Paper))
    assert len(result.scalars().all()) == 1


async def test_author_change_requeues_and_resets_status(sqlite_session):
    """An author change leaves title+abstract untouched but is inside
    metadata_hash, so it must put the paper back on the queue as PENDING."""
    service = IngestionService(sqlite_session, fake_adapter())
    await service.run(categories=["cs.AI"], start=0, max_results=10, total=10)
    [paper_id] = await _pending_ids(sqlite_session)
    await _mark_trained(sqlite_session, paper_id)

    revised_feed = FIXTURE.replace("<name>John Smith</name>", "<name>Jonathan Smith</name>")
    service_2 = IngestionService(sqlite_session, fake_adapter(revised_feed))
    result = await service_2.run(categories=["cs.AI"], start=0, max_results=10, total=10)

    assert result["upserted"] == 1
    assert result["flagged_for_embedding"] == 1
    assert await _pending_ids(sqlite_session) == [paper_id]

    papers = (await sqlite_session.execute(select(Paper))).scalars().all()
    assert len(papers) == 1
    assert papers[0].trained_status == TrainedStatus.PENDING
    # The previous vector is still stored and queryable until phase 2 replaces
    # it, so its timestamp is preserved rather than cleared.
    assert papers[0].trained_at is not None


async def test_bibliographic_change_updates_row_without_re_embedding(sqlite_session):
    """doi sits outside metadata_hash: the row must still be updated so the
    value lands in Postgres, but the paper must not be re-embedded."""
    service = IngestionService(sqlite_session, fake_adapter())
    await service.run(categories=["cs.AI"], start=0, max_results=10, total=10)
    [paper_id] = await _pending_ids(sqlite_session)
    await _mark_trained(sqlite_session, paper_id)

    revised_feed = FIXTURE.replace(
        "</entry>", '<arxiv:doi xmlns:arxiv="http://arxiv.org/schemas/atom">10.1000/xyz</arxiv:doi></entry>'
    )
    service_2 = IngestionService(sqlite_session, fake_adapter(revised_feed))
    result = await service_2.run(categories=["cs.AI"], start=0, max_results=10, total=10)

    assert result["upserted"] == 1
    assert result["flagged_for_embedding"] == 0
    assert await _pending_ids(sqlite_session) == []

    papers = (await sqlite_session.execute(select(Paper))).scalars().all()
    assert papers[0].doi == "10.1000/xyz"
    assert papers[0].trained_status == TrainedStatus.DONE


async def test_pagination_continues_past_a_page_of_skipped_papers(sqlite_session):
    """A page whose entries all lack doi and journal_ref yields no records, but
    must neither end pagination nor stall the start offset."""
    no_refs = FIXTURE.replace("<arxiv:journal_ref>J. Sample Res. 1 (2021)</arxiv:journal_ref>", "").replace(
        "<opensearch:totalResults>1</opensearch:totalResults>", "<opensearch:totalResults>2</opensearch:totalResults>"
    )
    kept = FIXTURE.replace("2101.00001", "2101.00002").replace(
        "<opensearch:totalResults>1</opensearch:totalResults>", "<opensearch:totalResults>2</opensearch:totalResults>"
    )
    starts: list[int] = []

    async def fake_get(url: str, params: dict, **kwargs) -> FakeResponse:
        starts.append(params["start"])
        return FakeResponse(no_refs if params["start"] == 0 else kept)

    service = IngestionService(sqlite_session, ArxivAdapter(throttle_seconds=0, http_get=fake_get))
    result = await service.run(categories=["cs.AI"], start=0, max_results=1, total=10)

    assert starts == [0, 1]
    assert result == {"fetched": 2, "skipped": 1, "upserted": 1, "flagged_for_embedding": 1}
    papers = (await sqlite_session.execute(select(Paper))).scalars().all()
    assert [p.arxiv_id for p in papers] == ["2101.00002"]

import logging
import time

from sqlalchemy.ext.asyncio import AsyncSession
from tqdm import tqdm

from app.adapters.arxiv_adapter import ArxivAdapter, ArxivBadRequestError
from app.repositories.author_repository import AuthorRepository
from app.repositories.category_repository import CategoryRepository
from app.models import Paper
from app.repositories.paper_repository import PaperRepository

logger = logging.getLogger(__name__)


class IngestionService:
    def __init__(self, session: AsyncSession, arxiv_adapter: ArxivAdapter | None = None) -> None:
        self._session = session
        self._arxiv = arxiv_adapter
        self._papers = PaperRepository(session)
        self._authors = AuthorRepository(session)
        self._categories = CategoryRepository(session)

    async def run(self, categories: list[str], start: int, max_results: int, total: int) -> dict:
        """Paginate through arXiv results and upsert into the DB.

        Idempotent: papers are keyed on arxiv_id alone (arXiv's own unique
        identifier), so re-running never duplicates rows. Every fetched paper
        is written, so fields outside metadata_hash stay current; only rows
        whose metadata_hash changed are flipped to TrainedStatus.PENDING.

        Nothing is handed to phase 2 directly — committing PENDING *is* the
        handoff, which is also what lets an interrupted run be picked up later.
        """
        started = time.monotonic()
        if self._arxiv is None:
            raise RuntimeError("IngestionService.run() requires an ArxivAdapter")
        logger.info(
            "phase 1 (ingestion) start: categories=%s start=%d page_size=%d total=%d",
            categories,
            start,
            max_results,
            total,
        )

        fetched = 0
        upserted = 0
        pages = 0
        flagged = 0
        progress = tqdm(total=total, desc="phase 1 ingestion", unit="paper", leave=False)

        try:
            while fetched < total:
                page_size = min(max_results, total - fetched)
                try:
                    fetched_page = await self._arxiv.query(
                        categories, start=start + fetched, max_results=page_size
                    ).fetch()
                    # Feed parsing + hashing is CPU-bound, so it runs in the process pool.
                    page = (await fetched_page.normalize_in_process()).get()
                except ArxivBadRequestError:
                    logger.error("arxiv rejected query params; stopping pagination")
                    break

                if not page["records"]:
                    logger.info("no more entries returned; stopping pagination")
                    break

                for record in page["records"]:
                    _, needs_embedding = await self._upsert_paper(record)
                    upserted += 1
                    flagged += needs_embedding

                await self._session.commit()

                fetched += len(page["records"])
                pages += 1
                progress.update(len(page["records"]))
                if page["total_results"] and (start + fetched) >= page["total_results"]:
                    break
        finally:
            progress.close()

        logger.info(
            "phase 1 (ingestion) end in %.2fs — summary: pages=%d fetched=%d upserted=%d flagged_for_embedding=%d",
            time.monotonic() - started,
            pages,
            fetched,
            upserted,
            flagged,
        )
        return {"fetched": fetched, "upserted": upserted, "flagged_for_embedding": flagged}

    async def _upsert_paper(self, record: dict) -> tuple[Paper, bool]:
        authors = [await self._authors.get_or_create(name) for name in record["authors"]]
        categories = [await self._categories.get_or_create(code) for code in record["categories"]]
        primary_category = None
        if record["primary_category"]:
            primary_category = await self._categories.get_or_create(record["primary_category"])

        return await self._papers.upsert(record, authors, categories, primary_category)

    async def wipe_dataset(self) -> None:
        await self._papers.wipe_all()

from datetime import datetime, timezone

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models import Author, Category, Paper, PaperEmbedding, TrainedStatus


class PaperRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_by_arxiv_id(self, arxiv_id: str) -> Paper | None:
        result = await self._session.execute(
            select(Paper)
            .options(selectinload(Paper.authors), selectinload(Paper.categories))
            .where(Paper.arxiv_id == arxiv_id)
        )
        return result.scalar_one_or_none()

    async def upsert(
        self,
        record: dict,
        authors: list[Author],
        categories: list[Category],
        primary_category: Category | None,
    ) -> tuple[Paper, bool]:
        """Insert or update a paper keyed on arxiv_id.

        The row is always written, so fields outside metadata_hash (doi,
        journal_ref, cross-listed categories) stay current. Returns
        (paper, needs_embedding) — True when the row is new or its
        metadata_hash changed, meaning the stored vector is now stale. Those
        rows are reset to TrainedStatus.PENDING.
        """
        existing = await self.get_by_arxiv_id(record["arxiv_id"])

        if existing is None:
            paper = Paper(
                arxiv_id=record["arxiv_id"],
                title=record["title"],
                abstract=record["abstract"],
                primary_category_id=primary_category.id if primary_category else None,
                published_date=record["published_date"],
                updated_date=record["updated_date"],
                doi=record["doi"],
                journal_ref=record["journal_ref"],
                metadata_hash=record["metadata_hash"],
                raw_metadata=record["raw_metadata"],
                trained_status=TrainedStatus.PENDING,
            )
            paper.authors = authors
            paper.categories = categories
            self._session.add(paper)
            await self._session.flush()
            return paper, True

        needs_embedding = existing.metadata_hash != record["metadata_hash"]

        existing.title = record["title"]
        existing.abstract = record["abstract"]
        existing.primary_category_id = primary_category.id if primary_category else None
        existing.published_date = record["published_date"]
        existing.updated_date = record["updated_date"]
        existing.doi = record["doi"]
        existing.journal_ref = record["journal_ref"]
        existing.metadata_hash = record["metadata_hash"]
        existing.raw_metadata = record["raw_metadata"]
        existing.authors = authors
        existing.categories = categories
        if needs_embedding:
            # trained_at is left alone — it still describes the vector that is
            # currently stored, which stays queryable until phase 2 replaces it.
            existing.trained_status = TrainedStatus.PENDING
        await self._session.flush()
        return existing, needs_embedding

    async def get_by_ids(self, paper_ids: list[int]) -> list[Paper]:
        if not paper_ids:
            return []
        result = await self._session.execute(select(Paper).where(Paper.id.in_(paper_ids)))
        return list(result.scalars().all())

    async def get_pending_ids(self) -> list[int]:
        """Ids of every row still owing a vector — the embedding phase's whole
        work queue. Ingestion commits PENDING before phase 2 starts, so this
        covers both what the current run changed and anything stranded by an
        earlier run that died between the phases.

        Only ids are selected: the rows themselves are loaded a chunk at a
        time, so a 10k-paper backlog costs ~10k ints here, not 10k abstracts.
        """
        result = await self._session.execute(
            select(Paper.id).where(Paper.trained_status == TrainedStatus.PENDING).order_by(Paper.id)
        )
        return list(result.scalars().all())

    async def mark_trained(self, paper_id: int) -> None:
        paper = await self._session.get(Paper, paper_id)
        if paper:
            paper.trained_at = datetime.now(timezone.utc)
            paper.trained_status = TrainedStatus.DONE
            await self._session.flush()

    async def commit(self) -> None:
        await self._session.commit()

    async def wipe_all(self) -> None:
        await self._session.execute(delete(PaperEmbedding))
        await self._session.execute(delete(Paper))
        await self._session.execute(delete(Author))
        await self._session.execute(delete(Category))
        await self._session.commit()

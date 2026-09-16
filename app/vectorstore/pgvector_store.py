from sqlalchemy import Select, delete, or_, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Paper, PaperEmbedding
from app.vectorstore.base import Embedding, VectorMatch, VectorStore


class PgVectorStore(VectorStore):
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def upsert(self, paper_id: int, arxiv_id: str, embedding: Embedding, metadata: dict) -> None:
        # Core-level insert against the raw table (not the ORM class) — the
        # ORM class's "metadata" attribute name is reserved by SQLAlchemy's
        # own Base.metadata, so an ORM-enabled insert(PaperEmbedding) can't
        # target the "metadata" column by that key.
        table = PaperEmbedding.__table__
        metadata = {**metadata, "arxiv_id": arxiv_id}
        stmt = insert(table).values(paper_id=paper_id, embedding=embedding, metadata=metadata)
        stmt = stmt.on_conflict_do_update(
            index_elements=[table.c.paper_id],
            set_={"embedding": embedding, "metadata": metadata},
        )
        await self._session.execute(stmt)
        await self._session.commit()

    async def query(self, embedding: Embedding, top_k: int) -> list[VectorMatch]:
        result = await self._session.execute(self._query_statement(embedding, top_k))
        return [
            VectorMatch(
                paper_id=row.paper_id,
                arxiv_id=row.metadata_.get("arxiv_id", ""),
                score=1 - row.distance,
                metadata=row.metadata_,
            )
            for row in result.all()
        ]

    @staticmethod
    def _query_statement(embedding: Embedding, top_k: int) -> Select:
        
        distance = PaperEmbedding.embedding.cosine_distance(embedding)
        return (
            select(
                PaperEmbedding.paper_id,
                PaperEmbedding.metadata_,
                distance.label("distance"),
            )
            .join(Paper, Paper.id == PaperEmbedding.paper_id)
            .where(or_(Paper.doi.is_not(None), Paper.journal_ref.is_not(None)))
            .order_by(distance)
            .limit(top_k)
        )

    async def delete_by_ids(self, paper_ids: list[int]) -> int:
        if not paper_ids:
            return 0
        result = await self._session.execute(
            delete(PaperEmbedding).where(PaperEmbedding.paper_id.in_(paper_ids))
        )
        await self._session.commit()
        return result.rowcount or 0

    async def delete_all(self) -> None:
        await self._session.execute(delete(PaperEmbedding))
        await self._session.commit()

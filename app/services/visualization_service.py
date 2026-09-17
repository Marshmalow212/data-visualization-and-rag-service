from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Author, Category, Paper, paper_authors, paper_categories


class VisualizationService:
    """Aggregations computed directly from the DB (never recomputed from
    raw arXiv data) for the charting API."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def all_stats(self, interval: str = "month", n: int = 10) -> dict:
        return {
            "papers_by_category_over_time": await self.papers_by_category_over_time(interval),
            "top_categories": await self.top_categories(n),
            "top_authors": await self.top_authors(n),
        }

    async def papers_by_category_over_time(self, interval: str = "month") -> list[dict]:
        bucket = func.date_trunc(interval, Paper.published_date)
        stmt = (
            select(bucket.label("period"), Category.code.label("category"), func.count(func.distinct(Paper.id)).label("paper_count"))
            .join(paper_categories, paper_categories.c.paper_id == Paper.id)
            .join(Category, Category.id == paper_categories.c.category_id)
            .group_by(bucket, Category.code)
            .order_by(bucket, Category.code)
        )
        result = await self._session.execute(stmt)
        return [
            {"period": row.period.date().isoformat(), "category": row.category, "paper_count": row.paper_count}
            for row in result.all()
        ]

    async def top_categories(self, n: int = 10) -> list[dict]:
        stmt = (
            select(Category.code.label("category"), func.count(func.distinct(Paper.id)).label("paper_count"))
            .join(paper_categories, paper_categories.c.category_id == Category.id)
            .join(Paper, Paper.id == paper_categories.c.paper_id)
            .group_by(Category.code)
            .order_by(func.count(func.distinct(Paper.id)).desc())
            .limit(n)
        )
        result = await self._session.execute(stmt)
        return [{"category": row.category, "paper_count": row.paper_count} for row in result.all()]

    async def top_authors(self, n: int = 10) -> list[dict]:
        stmt = (
            select(Author.name.label("author"), func.count(func.distinct(Paper.id)).label("paper_count"))
            .join(paper_authors, paper_authors.c.author_id == Author.id)
            .join(Paper, Paper.id == paper_authors.c.paper_id)
            .group_by(Author.name)
            .order_by(func.count(func.distinct(Paper.id)).desc())
            .limit(n)
        )
        result = await self._session.execute(stmt)
        return [{"author": row.author, "paper_count": row.paper_count} for row in result.all()]

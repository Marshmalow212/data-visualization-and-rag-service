from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Category


class CategoryRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_or_create(self, code: str) -> Category:
        result = await self._session.execute(select(Category).where(Category.code == code))
        category = result.scalar_one_or_none()
        if category is None:
            category = Category(code=code)
            self._session.add(category)
            await self._session.flush()
        return category

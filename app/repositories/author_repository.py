from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Author


class AuthorRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_or_create(self, name: str) -> Author:
        result = await self._session.execute(select(Author).where(Author.name == name))
        author = result.scalar_one_or_none()
        if author is None:
            author = Author(name=name)
            self._session.add(author)
            await self._session.flush()
        return author

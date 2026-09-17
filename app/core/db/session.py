from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import get_settings
import logging

logger = logging.getLogger(__name__)

settings = get_settings()

# QueuePool has no native "min": pool_size connections are kept open once
# created, and up to max_overflow extra ones are opened under load and closed
# when returned. So min = pool_size, max = pool_size + max_overflow.
engine = create_async_engine(
    settings.database_url,
    pool_pre_ping=True,
    pool_size=settings.db_pool_min_size,
    max_overflow=settings.db_pool_max_size - settings.db_pool_min_size,
    pool_timeout=settings.db_pool_timeout_seconds,
    pool_recycle=settings.db_pool_recycle_seconds,
)
# A session checks its connection out lazily and hands it back to the pool
# after every commit/rollback, so long jobs don't pin a connection between
# transactions.
async_session_factory = async_sessionmaker(engine, expire_on_commit=False)


async def warm_up_pool() -> None:
    """Open the minimum number of connections up front instead of on first use."""
    conns = [await engine.connect() for _ in range(settings.db_pool_min_size)]
    if len(conns) > 0:
        logger.info(f'Warm up pool: {len(conns)} database connections in pool successfully opened for check')
    for conn in conns:
        await conn.close()


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    async with async_session_factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise

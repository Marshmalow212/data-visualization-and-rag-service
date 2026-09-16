from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.vectorstore.base import VectorStore
from app.vectorstore.chroma_store import ChromaVectorStore
from app.vectorstore.pgvector_store import PgVectorStore

settings = get_settings()


class VectorStoreFactory:
    """Type-based factory selecting the vector backend via VECTOR_STORE env var."""

    @staticmethod
    def create(session: AsyncSession, backend: str | None = None) -> VectorStore:
        backend = backend or settings.vector_store
        if backend == "pgvector":
            return PgVectorStore(session)
        if backend == "chroma":
            return ChromaVectorStore()
        raise ValueError(f"Unknown vector store backend: {backend}")

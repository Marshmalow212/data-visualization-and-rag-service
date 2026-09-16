from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db.session import get_session
from app.llm.factory import LLMProviderFactory
from app.repositories.paper_repository import PaperRepository
from app.services.rag_service import RAGService
from app.services.visualization_service import VisualizationService
from app.vectorstore.factory import VectorStoreFactory
from app.config import get_llm_chat_provider_name


def get_visualization_service(session: AsyncSession = Depends(get_session)) -> VisualizationService:
    return VisualizationService(session)


def get_rag_service(session: AsyncSession = Depends(get_session)) -> RAGService:
    llm_provider = LLMProviderFactory.create(get_llm_chat_provider_name())
    vector_store = VectorStoreFactory.create(session)
    return RAGService(PaperRepository(session), llm_provider, vector_store)

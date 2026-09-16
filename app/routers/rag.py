from fastapi import APIRouter, Depends

from app.dependencies import get_rag_service
from app.schemas.rag import AskRequest, AskResponse
from app.services.rag_service import RAGService

router = APIRouter(tags=["rag"])


@router.post("/ask", response_model=AskResponse)
async def ask_question(
    request: AskRequest, service: RAGService = Depends(get_rag_service)
) -> AskResponse:
    result = await service.ask(request.question)
    return AskResponse(**result)

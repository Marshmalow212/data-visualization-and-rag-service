import logging
import time

from fastapi import APIRouter, BackgroundTasks

from app.adapters.arxiv_adapter import ArxivAdapter
from app.core.db.session import async_session_factory
from app.llm.factory import LLMProviderFactory
from app.repositories.paper_repository import PaperRepository
from app.schemas.ingestion import IngestRequest, IngestResponse
from app.services.embedding_service import EmbeddingService
from app.services.ingestion_service import IngestionService
from app.vectorstore.factory import VectorStoreFactory

logger = logging.getLogger(__name__)
router = APIRouter(tags=["ingestion"])


async def _run_ingestion_job(categories: list[str], start: int, max_results: int, total: int) -> None:
    started = time.monotonic()
    logger.info(
        "ingestion job start: categories=%s start=%d max_results=%d total=%d",
        categories,
        start,
        max_results,
        total,
    )

    llm_provider = LLMProviderFactory.create()
    try:
        async with async_session_factory() as session:
            ingestion_service = IngestionService(session, ArxivAdapter())
            result = await ingestion_service.run(
                categories=categories, start=start, max_results=max_results, total=total
            )

            vector_store = VectorStoreFactory.create(session)
            embedding_service = EmbeddingService(PaperRepository(session), llm_provider, vector_store)
            embed_result = await embedding_service.run()

        # Phase 2 drains the whole pending queue, so anything it embedded beyond
        # what this run flagged was stranded by an earlier run that died.
        recovered = max(0, embed_result["upserted"] - result["flagged_for_embedding"])
        if recovered:
            logger.warning("recovered %d paper(s) left PENDING by an earlier run", recovered)

        logger.info(
            "ingestion job end in %.2fs — summary: fetched=%d upserted=%d flagged_for_embedding=%d "
            "vectors_removed=%d vectors_upserted=%d recovered=%d",
            time.monotonic() - started,
            result["fetched"],
            result["upserted"],
            result["flagged_for_embedding"],
            embed_result["removed"],
            embed_result["upserted"],
            recovered,
        )
    except Exception:
        logger.exception("ingestion job failed after %.2fs", time.monotonic() - started)
    finally:
        if hasattr(llm_provider, "aclose"):
            await llm_provider.aclose()


@router.post("/ingest", response_model=IngestResponse, status_code=202)
async def trigger_ingestion(request: IngestRequest, background_tasks: BackgroundTasks) -> IngestResponse:
    background_tasks.add_task(
        _run_ingestion_job, request.categories, request.start, request.max_results, request.total
    )
    return IngestResponse(
        job_status="started",
        detail=f"Ingesting up to {request.total} papers from {request.categories} in the background.",
    )


@router.delete("/dataset", status_code=202)
async def wipe_dataset() -> IngestResponse:
    async with async_session_factory() as session:
        await IngestionService(session).wipe_dataset()

        vector_store = VectorStoreFactory.create(session)
        await vector_store.delete_all()
    return IngestResponse(job_status="completed", detail="Dataset wiped clean.")

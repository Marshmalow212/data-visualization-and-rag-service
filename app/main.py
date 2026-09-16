from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core import processpool, threadpool
from app.core.db.session import engine, warm_up_pool
from app.core.exceptions import AppError, app_error_handler
from app.core.logging import configure_logging
from app.routers import ingestion, rag, viz

configure_logging()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    await warm_up_pool()
    yield
    threadpool.shutdown()
    processpool.shutdown()
    await engine.dispose()


app = FastAPI(title="arXiv Ingest, Store, Visualize & RAG", lifespan=lifespan)

app.add_exception_handler(AppError, app_error_handler)

app.include_router(ingestion.router, prefix="/api/v1")
app.include_router(viz.router, prefix="/api/v1")
app.include_router(rag.router, prefix="/api/v1")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}

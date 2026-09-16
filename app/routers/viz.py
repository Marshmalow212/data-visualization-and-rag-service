from typing import Literal

from fastapi import APIRouter, Depends, Query

from app.dependencies import get_visualization_service
from app.schemas.viz import CategoryOverTimePoint, TopAuthor, TopCategory
from app.services.visualization_service import VisualizationService

router = APIRouter(prefix="/stats", tags=["visualization"])


@router.get("/papers-by-category-over-time", response_model=list[CategoryOverTimePoint])
async def papers_by_category_over_time(
    interval: Literal["month", "year"] = "month",
    service: VisualizationService = Depends(get_visualization_service),
) -> list[CategoryOverTimePoint]:
    rows = await service.papers_by_category_over_time(interval)
    return [CategoryOverTimePoint(**row) for row in rows]


@router.get("/top-categories", response_model=list[TopCategory])
async def top_categories(
    n: int = Query(default=10, ge=1, le=100),
    service: VisualizationService = Depends(get_visualization_service),
) -> list[TopCategory]:
    rows = await service.top_categories(n)
    return [TopCategory(**row) for row in rows]


@router.get("/top-authors", response_model=list[TopAuthor])
async def top_authors(
    n: int = Query(default=10, ge=1, le=100),
    service: VisualizationService = Depends(get_visualization_service),
) -> list[TopAuthor]:
    rows = await service.top_authors(n)
    return [TopAuthor(**row) for row in rows]

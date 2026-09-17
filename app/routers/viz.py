from typing import Literal

from fastapi import APIRouter, Depends, Query

from app.dependencies import get_visualization_service
from app.schemas.viz import StatsResponse
from app.services.visualization_service import VisualizationService

router = APIRouter(tags=["visualization"])


@router.get("/stats", response_model=StatsResponse)
async def stats(
    interval: Literal["month", "year"] = "month",
    n: int = Query(default=10, ge=1, le=100),
    service: VisualizationService = Depends(get_visualization_service),
) -> StatsResponse:
    
    return StatsResponse(**await service.all_stats(interval=interval, n=n))

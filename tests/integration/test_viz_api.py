from httpx import ASGITransport, AsyncClient

from app.dependencies import get_visualization_service
from app.main import app
from app.services.visualization_service import VisualizationService


class FakeVisualizationService(VisualizationService):
    """Real all_stats() over fake per-aggregation queries, so the combining
    logic is exercised without a database."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    async def papers_by_category_over_time(self, interval: str = "month") -> list[dict]:
        self.calls.append(("over_time", interval))
        return [{"period": "2024-01-01", "category": "cs.AI", "paper_count": 3}]

    async def top_categories(self, n: int = 10) -> list[dict]:
        self.calls.append(("top_categories", n))
        return [{"category": "cs.AI", "paper_count": 10}]

    async def top_authors(self, n: int = 10) -> list[dict]:
        self.calls.append(("top_authors", n))
        return [{"author": "Jane Doe", "paper_count": 5}]


async def _get(url: str, service: FakeVisualizationService):
    app.dependency_overrides[get_visualization_service] = lambda: service
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            return await client.get(url)
    finally:
        app.dependency_overrides.clear()


async def test_stats_returns_all_aggregations_with_defaults():
    service = FakeVisualizationService()
    response = await _get("/api/v1/stats", service)

    assert response.status_code == 200
    assert response.json() == {
        "papers_by_category_over_time": [{"period": "2024-01-01", "category": "cs.AI", "paper_count": 3}],
        "top_categories": [{"category": "cs.AI", "paper_count": 10}],
        "top_authors": [{"author": "Jane Doe", "paper_count": 5}],
    }
    assert service.calls == [("over_time", "month"), ("top_categories", 10), ("top_authors", 10)]


async def test_stats_passes_interval_and_n_through():
    service = FakeVisualizationService()
    response = await _get("/api/v1/stats?interval=year&n=5", service)

    assert response.status_code == 200
    assert service.calls == [("over_time", "year"), ("top_categories", 5), ("top_authors", 5)]


async def test_stats_rejects_invalid_params():
    assert (await _get("/api/v1/stats?interval=week", FakeVisualizationService())).status_code == 422
    assert (await _get("/api/v1/stats?n=500", FakeVisualizationService())).status_code == 422


async def test_old_per_aggregation_endpoints_are_removed():
    for path in ("papers-by-category-over-time", "top-categories", "top-authors"):
        assert (await _get(f"/api/v1/stats/{path}", FakeVisualizationService())).status_code == 404

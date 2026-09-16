from httpx import ASGITransport, AsyncClient

from app.dependencies import get_visualization_service
from app.main import app


class FakeVisualizationService:
    async def papers_by_category_over_time(self, interval: str) -> list[dict]:
        return [{"period": "2024-01-01", "category": "cs.AI", "paper_count": 3}]

    async def top_categories(self, n: int) -> list[dict]:
        return [{"category": "cs.AI", "paper_count": 10}]

    async def top_authors(self, n: int) -> list[dict]:
        return [{"author": "Jane Doe", "paper_count": 5}]


async def test_papers_by_category_over_time():
    app.dependency_overrides[get_visualization_service] = lambda: FakeVisualizationService()
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/api/v1/stats/papers-by-category-over-time")
        assert response.status_code == 200
        assert response.json() == [{"period": "2024-01-01", "category": "cs.AI", "paper_count": 3}]
    finally:
        app.dependency_overrides.clear()


async def test_top_categories():
    app.dependency_overrides[get_visualization_service] = lambda: FakeVisualizationService()
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/api/v1/stats/top-categories?n=5")
        assert response.status_code == 200
        assert response.json() == [{"category": "cs.AI", "paper_count": 10}]
    finally:
        app.dependency_overrides.clear()


async def test_top_authors():
    app.dependency_overrides[get_visualization_service] = lambda: FakeVisualizationService()
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/api/v1/stats/top-authors")
        assert response.status_code == 200
        assert response.json() == [{"author": "Jane Doe", "paper_count": 5}]
    finally:
        app.dependency_overrides.clear()

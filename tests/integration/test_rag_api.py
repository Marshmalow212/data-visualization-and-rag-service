from httpx import ASGITransport, AsyncClient

from app.dependencies import get_rag_service
from app.main import app


class FakeRAGServiceWithMatch:
    async def ask(self, question: str) -> dict:
        return {
            "answer": "Diffusion models are generative models that learn to reverse a noising process.",
            "sources": [{"arxiv_id": "2101.00001", "title": "A Paper on Diffusion Models", "score": 0.87}],
        }


class FakeRAGServiceNoMatch:
    async def ask(self, question: str) -> dict:
        return {"answer": "I couldn't find any papers in the dataset relevant to that question.", "sources": []}


async def test_ask_returns_grounded_answer_with_sources():
    app.dependency_overrides[get_rag_service] = lambda: FakeRAGServiceWithMatch()
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/v1/ask", json={"question": "What are diffusion models?"})
        assert response.status_code == 200
        body = response.json()
        assert "Diffusion" in body["answer"]
        assert body["sources"][0]["arxiv_id"] == "2101.00001"
    finally:
        app.dependency_overrides.clear()


async def test_ask_handles_no_match_honestly():
    app.dependency_overrides[get_rag_service] = lambda: FakeRAGServiceNoMatch()
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/v1/ask", json={"question": "Irrelevant question"})
        assert response.status_code == 200
        body = response.json()
        assert body["sources"] == []
        assert "couldn't find" in body["answer"]
    finally:
        app.dependency_overrides.clear()

from pathlib import Path

import httpx
import pytest

from app.adapters.arxiv_adapter import ArxivAdapter, ArxivBadRequestError
from app.core import http

FIXTURE = (Path(__file__).parent / "fixtures" / "sample_feed.xml").read_text()


@pytest.fixture
def mock_transport(monkeypatch):
    """Route every httpx.AsyncClient created by app.core.http through a handler."""
    state = {"handler": None}
    real_client = httpx.AsyncClient

    def client(**kwargs):
        return real_client(transport=httpx.MockTransport(state["handler"]), **kwargs)

    monkeypatch.setattr(http.httpx, "AsyncClient", client)
    return state


async def test_builder_chain_fetches_and_normalizes(mock_transport):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(request.url.params)
        return httpx.Response(200, text=FIXTURE)

    mock_transport["handler"] = handler
    adapter = ArxivAdapter(throttle_seconds=0)
    page = (await adapter.query(["cs.AI", "cs.LG"], start=5, max_results=10).fetch()).normalize().get()

    assert seen["search_query"] == "cat:cs.AI OR cat:cs.LG"
    assert seen["start"] == "5"
    assert seen["max_results"] == "10"
    assert [r["arxiv_id"] for r in page["records"]] == ["2101.00001"]
    assert page["total_results"] == 1


async def test_bad_request_is_not_retried(mock_transport):
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, text="bad")

    mock_transport["handler"] = handler
    adapter = ArxivAdapter(throttle_seconds=0).query(["cs.AI"], start=0, max_results=10)
    with pytest.raises(ArxivBadRequestError):
        await adapter.fetch()
    assert calls == 1


async def test_http_maps_status_codes(mock_transport):
    mock_transport["handler"] = lambda r: httpx.Response(503)
    with pytest.raises(http.HttpRetriableError):
        await http.get("http://example.com")

    mock_transport["handler"] = lambda r: httpx.Response(404)
    with pytest.raises(http.HttpError) as exc_info:
        await http.get("http://example.com")
    assert not isinstance(exc_info.value, http.HttpRetriableError)
    assert exc_info.value.status_code == 404

import pytest

from app.llm.factory import LLMProviderFactory
from app.llm.ollama_provider import OllamaProvider
from app.vectorstore.factory import VectorStoreFactory
from app.vectorstore.pgvector_store import PgVectorStore


def test_llm_factory_creates_ollama_provider():
    provider = LLMProviderFactory.create("ollama")
    assert isinstance(provider, OllamaProvider)


def test_llm_factory_rejects_unknown_provider():
    with pytest.raises(ValueError):
        LLMProviderFactory.create("does-not-exist")


def test_vector_store_factory_creates_pgvector_store():
    store = VectorStoreFactory.create(session=object(), backend="pgvector")
    assert isinstance(store, PgVectorStore)


def test_vector_store_factory_rejects_unknown_backend():
    with pytest.raises(ValueError):
        VectorStoreFactory.create(session=object(), backend="does-not-exist")


def test_llm_factory_creates_ollama_cloud_provider(monkeypatch):
    from app.llm import ollama_cloud_provider
    from app.llm.ollama_cloud_provider import OllamaCloudProvider

    monkeypatch.setattr(ollama_cloud_provider.settings, "ollama_cloud_api_key", "test-key")
    provider = LLMProviderFactory.create("ollama_cloud")
    assert isinstance(provider, OllamaCloudProvider)
    assert provider._chat_client.headers["Authorization"] == "Bearer test-key"


def test_ollama_cloud_provider_requires_api_key(monkeypatch):
    from app.llm import ollama_cloud_provider

    monkeypatch.setattr(ollama_cloud_provider.settings, "ollama_cloud_api_key", None)
    with pytest.raises(ValueError, match="OLLAMA_CLOUD_API_KEY"):
        LLMProviderFactory.create("ollama_cloud")


async def test_ollama_cloud_chats_on_cloud_and_embeds_locally():
    import httpx

    from app.llm.ollama_cloud_provider import OllamaCloudProvider

    seen: list[tuple[str, str]] = []

    def handler(host):
        def _handle(request: httpx.Request) -> httpx.Response:
            seen.append((host, request.url.path))
            if request.url.path == "/api/chat":
                return httpx.Response(200, json={"message": {"content": "cloud answer"}})
            return httpx.Response(200, json={"embedding": [0.1, 0.2]})

        return _handle

    local = httpx.AsyncClient(transport=httpx.MockTransport(handler("local")), base_url="http://local")
    cloud = httpx.AsyncClient(transport=httpx.MockTransport(handler("cloud")), base_url="https://ollama.com")
    provider = OllamaCloudProvider(http_client=local, cloud_client=cloud)

    assert await provider.chat("sys", "user") == "cloud answer"
    assert await provider.embed(["text"]) == [[0.1, 0.2]]
    assert seen == [("cloud", "/api/chat"), ("local", "/api/embeddings")]

    await local.aclose()
    await cloud.aclose()


def test_pgvector_query_only_returns_papers_with_doi_or_journal_ref():
    from sqlalchemy.dialects import postgresql

    stmt = PgVectorStore._query_statement([0.1] * 768, top_k=5)
    sql = str(stmt.compile(dialect=postgresql.dialect()))

    assert "JOIN papers ON papers.id = paper_embeddings.paper_id" in sql
    assert "papers.doi IS NOT NULL OR papers.journal_ref IS NOT NULL" in sql
    assert sql.index("WHERE") < sql.index("ORDER BY")

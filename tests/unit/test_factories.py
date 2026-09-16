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

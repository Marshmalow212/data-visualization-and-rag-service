from app.config import get_settings
from app.llm.base import LLMProvider
from app.llm.ollama_cloud_provider import OllamaCloudProvider
from app.llm.ollama_provider import OllamaProvider

settings = get_settings()


class LLMProviderFactory:
    """Type-based factory: 'ollama' (local) or 'ollama_cloud' (cloud chat,
    local embeddings). Add new providers here behind the same LLMProvider interface."""

    @staticmethod
    def create(provider: str | None = None) -> LLMProvider:
        provider = provider or settings.llm_provider
        if provider == "ollama":
            return OllamaProvider()
        if provider == "ollama_cloud":
            return OllamaCloudProvider()
        raise ValueError(f"Unknown LLM provider: {provider}")

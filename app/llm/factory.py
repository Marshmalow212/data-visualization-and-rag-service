from app.config import get_settings
from app.llm.base import LLMProvider
from app.llm.ollama_provider import OllamaProvider

settings = get_settings()


class LLMProviderFactory:
    """Type-based factory. Only 'ollama' is implemented; add new providers
    (e.g. OpenAIProvider) here behind the same LLMProvider interface."""

    @staticmethod
    def create(provider: str | None = None) -> LLMProvider:
        provider = provider or settings.llm_provider
        if provider == "ollama":
            return OllamaProvider()
        raise ValueError(f"Unknown LLM provider: {provider}")

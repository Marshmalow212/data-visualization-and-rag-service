import httpx

from app.config import get_settings
from app.llm.ollama_provider import OllamaProvider

settings = get_settings()


class OllamaCloudProvider(OllamaProvider):
    """Chat runs on Ollama Cloud (same /api/chat API, Bearer-key auth);
    embeddings stay on the local Ollama server.

    Embeddings are kept local because stored vectors must come from the same
    model as query vectors — switching chat to the cloud must not invalidate
    the existing index or require a full re-embed."""

    def __init__(
        self,
        http_client: httpx.AsyncClient | None = None,
        cloud_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(http_client)
        if cloud_client is None and not settings.ollama_cloud_api_key:
            raise ValueError("OLLAMA_CLOUD_API_KEY is required when LLM_PROVIDER=ollama_cloud")
        self._chat_client = cloud_client or httpx.AsyncClient(
            base_url=settings.ollama_cloud_base_url,
            headers={"Authorization": f"Bearer {settings.ollama_cloud_api_key}"},
            timeout=120.0,
        )
        self._owns_cloud_client = cloud_client is None
        self._chat_model = settings.ollama_cloud_chat_model

    async def aclose(self) -> None:
        await super().aclose()
        if self._owns_cloud_client:
            await self._chat_client.aclose()

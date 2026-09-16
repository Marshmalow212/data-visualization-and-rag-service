import asyncio

import httpx

from app.config import get_settings
from app.llm.base import LLMProvider

settings = get_settings()


class OllamaProvider(LLMProvider):
    def __init__(self, http_client: httpx.AsyncClient | None = None) -> None:
        self._client = http_client or httpx.AsyncClient(base_url=settings.ollama_base_url, timeout=120.0)
        self._owns_client = http_client is None
        # Chat can target a different server/model than embeddings (see OllamaCloudProvider).
        self._chat_client = self._client
        self._chat_model = settings.ollama_chat_model

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        # Requests are pure network I/O, so they run concurrently on the event
        # loop (no threads needed), capped so Ollama isn't flooded.
        semaphore = asyncio.Semaphore(settings.ollama_embed_concurrency)

        async def embed_one(text: str) -> list[float]:
            async with semaphore:
                response = await self._client.post(
                    "/api/embeddings", json={"model": settings.ollama_embed_model, "prompt": text}
                )
            response.raise_for_status()
            return response.json()["embedding"]

        # gather keeps input order, so vectors still line up with texts.
        return await asyncio.gather(*(embed_one(text) for text in texts))

    async def chat(self, system_prompt: str, user_prompt: str) -> str:
        response = await self._chat_client.post(
            "/api/chat",
            json={
                "model": self._chat_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
            },
        )
        response.raise_for_status()
        return response.json()["message"]["content"]

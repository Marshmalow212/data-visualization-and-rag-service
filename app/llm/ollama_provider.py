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
        semaphore = asyncio.Semaphore(settings.embedding_chunk_size)

        async def embed_one(text: str) -> list[float]:
            async with semaphore:
                response = await self._client.post(
                    "/api/embed",
                    json={
                        "model": settings.ollama_embed_model,
                        "input": [text],
                        "dimensions": settings.embedding_dim,
                    },
                )
            response.raise_for_status()
            [vector] = response.json()["embeddings"]
            if len(vector) != settings.embedding_dim:
                raise ValueError(
                    f"{settings.ollama_embed_model} returned {len(vector)} dims, expected EMBEDDING_DIM="
                    f"{settings.embedding_dim}; the model may not support the dimensions option"
                )
            return vector

        # gather keeps input order, so vectors still line up with texts.
        return await asyncio.gather(*(embed_one(text) for text in texts))

    async def chat(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self._chat_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
        }
        response = await self._chat_client.post(
            "/api/chat",
            json=payload,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]

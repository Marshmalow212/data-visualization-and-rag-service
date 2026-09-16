from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Strategy interface for chat + embedding generation, selected via LLMProviderFactory."""

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text, same order."""

    @abstractmethod
    async def chat(self, system_prompt: str, user_prompt: str) -> str:
        """Return the model's text answer for a single-turn prompt."""

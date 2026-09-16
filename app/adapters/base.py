from abc import ABC, abstractmethod
from typing import Any, Self

from app.core.processpool import run_in_process
from app.normalizers.base import BaseNormalizer


class BaseAdapter(ABC):
    """Chainable: `(await adapter.fetch()).normalize().get()`."""

    normalizer: BaseNormalizer

    def __init__(self) -> None:
        self._response: Any = None

    @abstractmethod
    async def call(self) -> Any:
        """Call the source and return its raw response."""

    async def fetch(self) -> Self:
        self._response = await self.call()
        return self

    def normalize(self) -> Self:
        self._response = self.normalizer.normalize(self._response)
        return self

    async def normalize_in_process(self) -> Self:
        """normalize(), but in the process pool so parsing a large page doesn't
        block the event loop. The normalizer must be picklable."""
        self._response = await run_in_process(self.normalizer.normalize, self._response)
        return self

    def get(self) -> Any:
        return self._response

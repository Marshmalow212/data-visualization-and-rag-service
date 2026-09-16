from abc import ABC, abstractmethod
from typing import Any


class BaseNormalizer(ABC):
    @abstractmethod
    def normalize(self, raw: Any) -> Any:
        """Turn a source's raw response into the shape the pipeline consumes."""

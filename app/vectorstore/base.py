from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

# A single embedding: either a plain list or a row of the reusable float32
# buffer EmbeddingService fills per chunk. Both pgvector and Chroma accept a
# numpy array directly, so the row is passed through without copying.
Embedding = Sequence[float] | np.ndarray


@dataclass
class VectorMatch:
    paper_id: int
    arxiv_id: str
    score: float
    metadata: dict = field(default_factory=dict)


class VectorStore(ABC):
    """Strategy interface for embedding storage, selected via VectorStoreFactory."""

    @abstractmethod
    async def upsert(self, paper_id: int, arxiv_id: str, embedding: Embedding, metadata: dict) -> None:
        """Insert or replace the embedding + metadata for a paper.

        metadata carries what's needed to show sources for a grounded answer
        without a DB round-trip: title, authors, primary_category, doi, link.
        """

    @abstractmethod
    async def query(self, embedding: Embedding, top_k: int) -> list[VectorMatch]:
        """Return the top_k nearest papers, most similar first."""

    @abstractmethod
    async def delete_by_ids(self, paper_ids: list[int]) -> int:
        """Remove the embeddings for these papers, returning how many existed."""

    @abstractmethod
    async def delete_all(self) -> None:
        """Wipe all stored embeddings (used by the dataset wipe endpoint)."""

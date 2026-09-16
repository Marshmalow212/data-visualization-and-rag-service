import chromadb

from app.config import get_settings
from app.vectorstore.base import Embedding, VectorMatch, VectorStore

settings = get_settings()

_COLLECTION_NAME = "paper_embeddings"


class ChromaVectorStore(VectorStore):
    """Embeddings keyed by the paper's database row id, with the full
    source metadata (arxiv_id, title, authors, category, doi, link) stored
    alongside so query results carry everything needed to show sources
    without a DB round-trip."""

    def __init__(self) -> None:
        self._client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
        self._collection = self._client.get_or_create_collection(_COLLECTION_NAME)

    async def upsert(self, paper_id: int, arxiv_id: str, embedding: Embedding, metadata: dict) -> None:
        self._collection.upsert(
            ids=[str(paper_id)],
            embeddings=[embedding],
            metadatas=[{**metadata, "arxiv_id": arxiv_id}],
        )

    async def query(self, embedding: Embedding, top_k: int) -> list[VectorMatch]:
        result = self._collection.query(query_embeddings=[embedding], n_results=top_k)
        matches = []
        ids = result["ids"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]
        for paper_id, metadata, distance in zip(ids, metadatas, distances):
            matches.append(
                VectorMatch(
                    paper_id=int(paper_id),
                    arxiv_id=metadata.get("arxiv_id", ""),
                    score=1 - distance,
                    metadata=metadata,
                )
            )
        return matches

    async def delete_by_ids(self, paper_ids: list[int]) -> int:
        if not paper_ids:
            return 0
        # Chroma's delete() reports nothing, so the ids that actually exist are
        # read back first to get an accurate removed count.
        existing = self._collection.get(ids=[str(pid) for pid in paper_ids])["ids"]
        if existing:
            self._collection.delete(ids=existing)
        return len(existing)

    async def delete_all(self) -> None:
        self._client.delete_collection(_COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(_COLLECTION_NAME)

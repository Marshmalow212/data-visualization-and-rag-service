import chromadb

from app.config import get_settings
from app.core.threadpool import run_in_thread
from app.vectorstore.base import Embedding, VectorMatch, VectorStore

settings = get_settings()

_COLLECTION_NAME = "paper_embeddings"


class ChromaVectorStore(VectorStore):

    def __init__(self) -> None:
        self._client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
        self._collection = self._client.get_or_create_collection(_COLLECTION_NAME)

    async def upsert(self, paper_id: int, arxiv_id: str, embedding: Embedding, metadata: dict) -> None:
        await run_in_thread(
            self._collection.upsert,
            ids=[str(paper_id)],
            embeddings=[embedding],
            metadatas=[{**metadata, "arxiv_id": arxiv_id}],
        )

    async def query(self, embedding: Embedding, top_k: int) -> list[VectorMatch]:
        filter_conditions = {"$or": [{"doi": {"$ne": ""}}, {"journal_ref": {"$ne": ""}}]}
        result = await run_in_thread(self._collection.query, query_embeddings=[embedding], n_results=top_k, where=filter_conditions)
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
        
        existing = (await run_in_thread(self._collection.get, ids=[str(pid) for pid in paper_ids]))["ids"]
        if existing:
            await run_in_thread(self._collection.delete, ids=existing)
        return len(existing)

    async def delete_all(self) -> None:
        await run_in_thread(self._client.delete_collection, _COLLECTION_NAME)
        self._collection = await run_in_thread(self._client.get_or_create_collection, _COLLECTION_NAME)

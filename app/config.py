from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Database
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/arxiv"
    db_pool_min_size: int = Field(default=2, ge=1)
    db_pool_max_size: int = Field(default=10, ge=1)
    db_pool_timeout_seconds: float = 30.0
    db_pool_recycle_seconds: int = 1800

    # Worker pools: threads for blocking I/O, processes for CPU-bound parsing
    thread_pool_max_workers: int = Field(default=4, ge=1)
    process_pool_max_workers: int = Field(default=2, ge=1)

    # Vector store
    vector_store: str = "pgvector"
    chroma_host: str = "chroma"
    chroma_port: int = 8000
    embedding_dim: int = 768

    # LLM provider
    llm_provider: str = "ollama"
    llm_chat_provider: str | None = None
    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "gemma2:2b-instruct-q4_0"
    ollama_embed_concurrency: int = Field(default=4, ge=1)
    ollama_embed_model: str = "nomic-embed-text"
    # Ollama Cloud (LLM_PROVIDER=ollama_cloud): chat only, embeddings stay local
    ollama_cloud_base_url: str = "https://ollama.com"
    ollama_cloud_api_key: str | None = None
    ollama_cloud_chat_model: str = "gemma4:31b-cloud"

    # RAG
    rag_top_k: int = 20
    rag_min_similarity: float = 0.7

    # Embedding
    # Papers per chunk. One reusable (chunk_size x embedding_dim) float32 buffer
    # is allocated per run, so peak memory is bounded by this, not by corpus size.
    embedding_chunk_size: int = 64

    # arXiv ingestion
    arxiv_base_url: str = "https://export.arxiv.org/api/query"
    arxiv_throttle_seconds: float = 3.0
    arxiv_user_agent: str = "pipelinco-arxiv-ingestion/1.0"

    # App
    log_level: str = "INFO"

    @model_validator(mode="after")
    def _check_pool_bounds(self) -> "Settings":
        if self.db_pool_max_size < self.db_pool_min_size:
            raise ValueError("DB_POOL_MAX_SIZE must be >= DB_POOL_MIN_SIZE")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()


def get_llm_chat_provider_name() -> str:
    return get_settings().llm_chat_provider or None
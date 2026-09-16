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

    # Worker pools (None = Python's default: min(32, cpus + 4) threads / cpus processes)
    thread_pool_max_workers: int | None = Field(default=None, ge=1)
    process_pool_max_workers: int | None = Field(default=None, ge=1)

    # Vector store
    vector_store: str = "pgvector"
    chroma_host: str = "chroma"
    chroma_port: int = 8000
    embedding_dim: int = 768

    # LLM provider
    llm_provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "gemma2:2b-instruct-q4_0"
    ollama_embed_model: str = "nomic-embed-text"

    # RAG
    rag_top_k: int = 5
    rag_min_similarity: float = 0.3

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

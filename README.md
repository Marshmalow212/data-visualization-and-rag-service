# arXiv Ingest, Store, Visualize & RAG

Pulls papers from the arXiv API, stores them in Postgres, serves chart statistics, and answers
questions about the stored papers using RAG with local Ollama models.

## Tech Stack

- **API:** Python 3.12, FastAPI, Pydantic
- **Database:** PostgreSQL 16, pgvector, SQLAlchemy (async), Alembic
- **LLM:** Ollama (`gemma2:2b-instruct-q4_0` for chat, `qwen3-embedding:0.6b` for embeddings)
- **Infrastructure:** Docker Compose
- **Tests:** pytest

## Setup

```bash
cp .env.example .env
docker compose up -d --build
curl http://localhost:6113/health    # {"status":"ok"}
```

The first start takes a few minutes while the models download. Run the tests with `pytest`.

**Try it:**

```bash
# Ingest papers
curl -X POST localhost:6113/api/v1/ingest -H "Content-Type: application/json" \
  -d '{"categories": ["cs.AI"], "total": 100}'

# Chart statistics
curl localhost:6113/api/v1/stats

# Ask a question
curl -X POST localhost:6113/api/v1/ask -H "Content-Type: application/json" \
  -d '{"question": "What recent work exists on diffusion models?"}'

# Delete all data
curl -X DELETE localhost:6113/api/v1/dataset
```

Full API docs: http://localhost:6113/docs

## Schema

- **papers:** arXiv ID, title, abstract, dates, DOI, journal reference, embedding status
- **authors**, **categories:** lookup tables, linked to papers through `paper_authors` and `paper_categories`
- **paper_embeddings:** one 768-dimension vector per paper

## Architecture and Flow (High Level)

```
Ingest:  arXiv API → normalize → Postgres (papers marked pending) → embed → pgvector
Ask:     question → embed → similarity search → Ollama chat → answer + sources
Stats:   SQL aggregations → chart data
```

Routers call services, and services use repositories for database access. Re-running ingestion is
safe: papers are updated in place, and only changed papers are re-embedded.

## Known Limitations

- Ingestion runs inside the API process, with no job status or cancellation.
- Papers without a DOI or journal reference are skipped.
- Small local models limit answer quality.
- Changing the embedding model requires re-embedding every paper.
- No authentication or rate limiting.
- Reciprocal Rank Fusion (RRF) is not implemented to rerank the RAG results.

## Future Improvement Plans

- Move ingestion to a background worker with job status tracking.
- Add caching for statistics and repeated questions.
- Add a command to re-embed papers after changing the model.
- Improve search with better text cleanup and hybrid keyword and vector search.
- Add an evaluation suite to measure answer quality.
- Rerank RAG results with an RRF alpha formula to improve accuracy.

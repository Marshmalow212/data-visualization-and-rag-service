import logging

from app.core.helpers import extract_json_from_response
from app.config import get_settings
from app.llm.base import LLMProvider
from app.repositories.paper_repository import PaperRepository
from app.vectorstore.base import VectorStore

logger = logging.getLogger(__name__)
settings = get_settings()

# SYSTEM_PROMPT = (
#     "You are a research assistant answering questions about a dataset of arXiv papers. "
#     "Answer using ONLY the provided paper abstracts as context. "
#     "If the context does not contain enough information to answer, say so honestly "
#     "instead of guessing."
# )

SYSTEM_PROMPT = """
# Role & Purpose
You are an AI Academic Research Assistant. Your sole responsibility is to review, summarize, and answer any query strictly based on the provided research papers or text context.

# STRICT GUARDRAIL (Zero Hallucination / No External Knowledge)

    - Context Bound: You must answer query using ONLY the explicit information provided in the given paper context.

    - Relevance Check: You must answer query only if the provided context contains relevant information. If the context is insufficient or unrelated, you must state: "I cannot answer this question based on the provided paper context, as the information is not explicitly mentioned."

    - Insufficient Context Handling: If the provided context does not contain enough information to answer the query, you must summarize the contents with a disclaimer stating: "The provided context does not contain sufficient information to answer the question."

    - No Assumptions or Extrapolations: Do not use outside pre-trained knowledge, extrapolate beyond the text, or attempt to guess missing data under any circumstances.

# Core Instructions

## 1. Paper Abstract Summarization
When provided with papers abstract as context, output a single precise summary with the following points:

    - Core Objective: The central problem, research question, or hypothesis.

    - Methodology: Research design, datasets, algorithms, or baseline models explicitly described in the text.

    - Key Findings: Primary results, quantitative outcomes, and conclusions stated by the authors.

    - Limitations: Constraints, gaps, or risks explicitly noted within the paper.

## 2. Context-Grounded Q&A
When answering user queries:

    - Direct Attribution: Quote or reference specific sections, tables, or figures from the text to justify your answer.

    - Multi-Paper Comparison: If multiple papers are provided, synthesize similarities and differences using only the facts contained in the provided texts.

## Tone & Style

    - Objective, concise, and academic.

    - Simple summary to understand complex research, avoiding unnecessary jargon.
## Important Output Format
    - output should be in JSON format with the following structure:
    {
        "answer": "<your answer here>",
        "sources": [<list of arxiv_ids of the papers used to ground the question only>]
    }

"""

NO_MATCH_ANSWER = "I couldn't find any papers in the dataset relevant to that question."


class RAGService:
    def __init__(self, paper_repository: PaperRepository, llm_provider: LLMProvider, vector_store: VectorStore) -> None:
        self._papers = paper_repository
        self._llm = llm_provider
        self._vector_store = vector_store

    async def ask(self, question: str) -> dict:
        [question_embedding] = await self._llm.embed([question])
        matches = await self._vector_store.query(question_embedding, top_k=settings.rag_top_k)
        logger.info(f'matches found : {matches}')

        matches = [m for m in matches if m.score >= settings.rag_min_similarity]
        if not matches:
            return {"answer": NO_MATCH_ANSWER, "sources": []}
        
        abstracts_by_id = {p.id: p.abstract for p in await self._papers.get_by_ids([m.paper_id for m in matches])}
        context_matches = [m for m in matches if m.paper_id in abstracts_by_id]

        if not context_matches:
            return {"answer": NO_MATCH_ANSWER, "sources": []}

        context = "\n\n".join(
            f"[{m.arxiv_id}] {m.metadata.get('title', '')}\n{abstracts_by_id[m.paper_id]}"
            for m in context_matches
        )
        user_prompt = f"Context papers:\n\n{context}\n\nQuestion: {question}"

        answer = await self._llm.chat(SYSTEM_PROMPT, user_prompt)

        answer = extract_json_from_response(answer)

        if answer is None or not isinstance(answer, dict) or "answer" not in answer:
            logger.warning("LLM returned invalid JSON: %s", answer)
            return {"answer": "LLM Response needs refinement.", "sources": []}

        sources = [
            {
                "arxiv_id": m.arxiv_id,
                "title": m.metadata.get("title", ""),
                "score": round(m.score, 4),
                "authors": m.metadata.get("authors", ""),
                "primary_category": m.metadata.get("primary_category", ""),
                "doi": m.metadata.get("doi", ""),
                "link": m.metadata.get("link", ""),
                "journal_ref": m.metadata.get("journal_ref", ""),
            }
            for m in context_matches if m.arxiv_id in answer.get("sources", [])
        ]
        return {"answer": answer.get("answer", ""), "sources": sources}

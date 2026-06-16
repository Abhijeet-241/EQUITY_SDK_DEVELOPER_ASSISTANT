"""Ask-mode RAG pipeline."""

import logging
import re
from typing import List, Optional

from langchain_core.output_parsers import StrOutputParser

from app.config import config
from app.models.ollama_client import (
    classify_query_complexity,
    get_chat_model_for_tokens,
    with_resilience,
)
from app.rag.prompt import RAG_PROMPT, SYSTEM_PROMPT
from app.rag.retriever import retrieve_for_question
from app.tokens.budget import build_breakdown, default_budget, estimate_tokens, trim_history

logger = logging.getLogger(__name__)

INSUFFICIENT_CONTEXT_MSG = (
    "I don't have enough information in the indexed docs to answer that "
    "confidently. Try rephrasing, or re-index the corpus if the relevant "
    "document is missing."
)

_CITATION_RE = re.compile(r"\[(\d+)\]")

# Canonical refusal stem the system prompt instructs the model to emit when the
# context does not contain the answer. Detected so we can report grounded=False
# honestly even though retrieval returned (weakly-similar) chunks.
_REFUSAL_STEM = "i don't have enough information"


def _is_refusal(answer: str) -> bool:
    return _REFUSAL_STEM in (answer or "").lower()


def _validate_citations(answer: str, n_sources: int) -> List[int]:
    """Return any cited indices that point outside the provided sources.

    A non-empty result means the model invented a citation — a hallucination
    signal we surface rather than silently trust.
    """
    cited = {int(m) for m in _CITATION_RE.findall(answer)}
    return sorted(i for i in cited if i < 1 or i > n_sources)


def ask(
    question: str,
    history: Optional[List[dict]] = None,
) -> dict:
    """Run the RAG Ask pipeline.

    Returns a dict with answer, sources, chunks, token_breakdown, router, and
    grounding metadata (best similarity, invalid citations, whether the
    insufficient-context guard fired).
    """
    question = (question or "").strip()[: config.MAX_INPUT_CHARS]
    if not question:
        return {
            "answer": "Please enter a question.",
            "sources": [], "chunks": [], "token_breakdown": {},
            "router": "simple", "grounded": False,
        }

    history = history or []
    budget = default_budget()
    max_context = budget.input_budget

    history_trimmed = trim_history(history, max_tokens=max_context // 4)
    history_text = "\n".join(
        f"{m.get('role', 'user')}: {m.get('content', '')}" for m in history_trimmed
    )
    reserved = estimate_tokens(history_text) + estimate_tokens(question) + estimate_tokens(SYSTEM_PROMPT) + 100
    context_budget = max(500, max_context - reserved)

    context, sources, chunks = retrieve_for_question(question, context_budget)
    best_similarity = max((c.similarity for c in chunks), default=0.0)

    breakdown = build_breakdown(
        system=SYSTEM_PROMPT, context=context, history=history_trimmed, question=question,
    )

    # --- Hallucination guard: refuse to answer with no grounding ----------
    if not chunks or best_similarity < config.RELEVANCE_MIN_SIMILARITY:
        logger.info(
            "Insufficient context (chunks=%d, best_sim=%.3f < %.3f); skipping LLM",
            len(chunks), best_similarity, config.RELEVANCE_MIN_SIMILARITY,
        )
        return {
            "answer": INSUFFICIENT_CONTEXT_MSG,
            # No grounded answer => no citations (keeps the UI honest).
            "sources": [],
            "chunks": [{"source": c.source, "title": c.title, "score": c.score} for c in chunks],
            "token_breakdown": _breakdown_dict(breakdown),
            "router": classify_query_complexity(question),
            "grounded": False,
            "best_similarity": round(best_similarity, 4),
        }

    llm = get_chat_model_for_tokens(breakdown.total_input)
    chain = with_resilience(RAG_PROMPT | llm | StrOutputParser())

    try:
        answer = chain.invoke({"context": context, "question": question})
    except Exception as e:
        logger.exception("RAG generation failed")
        return {
            "answer": f"Generation failed: {e}",
            "sources": sources,
            "chunks": [{"source": c.source, "title": c.title, "score": c.score} for c in chunks],
            "token_breakdown": _breakdown_dict(breakdown),
            "router": classify_query_complexity(question),
            "grounded": False,
            "error": str(e),
        }

    invalid_citations = _validate_citations(answer, len(sources))
    if invalid_citations:
        logger.warning("Answer cited out-of-range sources: %s", invalid_citations)

    # The model is the authoritative grounding signal: if it emitted the
    # refusal stem, the retrieved chunks did not actually support an answer, so
    # report grounded=False and drop the (misleading) citation list.
    refused = _is_refusal(answer)
    return {
        "answer": answer,
        "sources": [] if refused else sources,
        "chunks": [
            {"source": c.source, "title": c.title, "score": c.score, "similarity": c.similarity}
            for c in chunks
        ],
        "token_breakdown": _breakdown_dict(breakdown),
        "router": classify_query_complexity(question),
        "grounded": not refused,
        "best_similarity": round(best_similarity, 4),
        "invalid_citations": invalid_citations,
    }


def _breakdown_dict(breakdown) -> dict:
    return {
        "system": breakdown.system,
        "context": breakdown.context,
        "history": breakdown.history,
        "question": breakdown.question,
        "total_input": breakdown.total_input,
        "output_reserve": breakdown.output_reserve,
        "max_context": breakdown.max_context,
    }

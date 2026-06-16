"""Token estimation and context budget allocation."""

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional

from app.config import config

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _encoder():
    """Lazily load a tiktoken encoder; ``None`` if tiktoken is unavailable."""
    try:
        import tiktoken

        return tiktoken.get_encoding(config.TIKTOKEN_ENCODING)
    except Exception as e:  # pragma: no cover - environment dependent
        logger.warning("tiktoken unavailable, falling back to char heuristic: %s", e)
        return None


def estimate_tokens(text: str) -> int:
    """Accurate token count via tiktoken, with a ~4-chars/token fallback.

    tiktoken's cl100k_base is not the Llama tokenizer, but it is far closer to
    real subword counts than len//4 and keeps us safely inside the context
    window for budget decisions.
    """
    if not text:
        return 0
    enc = _encoder()
    if enc is not None:
        try:
            return max(1, len(enc.encode(text)))
        except Exception:
            pass
    return max(1, len(text) // 4)


@dataclass
class TokenBudget:
    max_context: int
    output_reserve: int

    @property
    def input_budget(self) -> int:
        return max(0, self.max_context - self.output_reserve)


@dataclass
class TokenBreakdown:
    system: int
    context: int
    history: int
    question: int
    total_input: int
    output_reserve: int
    max_context: int


def trim_chunks_to_budget(
    chunks: List[str],
    max_tokens: int,
    overlap_reserve: int = 0,
) -> List[str]:
    """Keep chunks until token budget is reached (first chunks prioritized)."""
    budget = max_tokens - overlap_reserve
    selected: List[str] = []
    used = 0
    for chunk in chunks:
        cost = estimate_tokens(chunk)
        if used + cost > budget and selected:
            break
        if used + cost > budget:
            # Allow at least one chunk if empty
            if not selected:
                selected.append(chunk[: budget * 4])
            break
        selected.append(chunk)
        used += cost
    return selected


def trim_history(
    messages: List[dict],
    max_tokens: int,
    keep_last: int = 4,
) -> List[dict]:
    """Keep system + last N conversation turns within token budget."""
    if not messages:
        return []
    system_msgs = [m for m in messages if m.get("role") == "system"]
    other = [m for m in messages if m.get("role") != "system"]
    trimmed = other[-keep_last * 2 :] if keep_last else other
    result = system_msgs + trimmed
    while estimate_tokens(" ".join(m.get("content", "") for m in result)) > max_tokens and len(trimmed) > 2:
        trimmed = trimmed[2:]
        result = system_msgs + trimmed
    return result


def build_breakdown(
    system: str,
    context: str,
    history: List[dict],
    question: str,
) -> TokenBreakdown:
    history_text = " ".join(m.get("content", "") for m in history)
    system_t = estimate_tokens(system)
    context_t = estimate_tokens(context)
    history_t = estimate_tokens(history_text)
    question_t = estimate_tokens(question)
    total = system_t + context_t + history_t + question_t
    return TokenBreakdown(
        system=system_t,
        context=context_t,
        history=history_t,
        question=question_t,
        total_input=total,
        output_reserve=config.OUTPUT_TOKEN_RESERVE,
        max_context=config.MAX_CONTEXT_TOKENS,
    )


def default_budget() -> TokenBudget:
    return TokenBudget(
        max_context=config.MAX_CONTEXT_TOKENS,
        output_reserve=config.OUTPUT_TOKEN_RESERVE,
    )

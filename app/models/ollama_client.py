"""Ollama chat and embedding clients.

Centralises model construction so timeouts, retries, temperature and the
context-window sizing policy live in one place.
"""

import logging
from functools import lru_cache
from typing import Optional

from langchain_ollama import ChatOllama, OllamaEmbeddings

from app.config import config

logger = logging.getLogger(__name__)

# Ollama context windows are allocated in whole tokens; round up to these steps
# so small queries get a small (fast) KV cache and large ones still fit.
_CTX_STEPS = (2048, 4096, 8192, 16384, 32768)


@lru_cache(maxsize=1)
def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=config.EMBED_MODEL,
        base_url=config.OLLAMA_BASE_URL,
    )


def _fit_ctx(required_tokens: int) -> int:
    """Smallest standard context window that holds ``required_tokens``.

    Never smaller than what the caller needs (prevents silent truncation),
    never larger than the configured maximum.
    """
    target = min(required_tokens, config.MAX_CONTEXT_TOKENS)
    for step in _CTX_STEPS:
        if step >= target:
            return min(step, config.MAX_CONTEXT_TOKENS)
    return config.MAX_CONTEXT_TOKENS


def get_chat_model(
    temperature: Optional[float] = None,
    num_ctx: Optional[int] = None,
) -> ChatOllama:
    """Build a ChatOllama with a request timeout.

    Returns the raw model so callers can still ``.bind_tools(...)``. Use
    :func:`with_resilience` (or ``.with_retry``) to add transient-error retries
    around an invoke/chain.
    """
    return ChatOllama(
        model=config.CHAT_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=config.LLM_TEMPERATURE if temperature is None else temperature,
        num_ctx=num_ctx,
        num_predict=config.OUTPUT_TOKEN_RESERVE,
        client_kwargs={"timeout": config.OLLAMA_TIMEOUT},
    )


def with_resilience(runnable):
    """Wrap any Runnable (model, bound model, or chain) with retry/backoff."""
    return runnable.with_retry(
        stop_after_attempt=config.OLLAMA_MAX_RETRIES + 1,
        wait_exponential_jitter=True,
    )


def classify_query_complexity(question: str) -> str:
    """Router signal (Topic 8): used for telemetry / display only.

    Context-window sizing is now driven by the *actual* assembled prompt size
    in the RAG chain, not by this heuristic, so it can never under-size the
    window and truncate retrieved context.
    """
    from app.tokens.budget import estimate_tokens

    return "complex" if estimate_tokens(question) > 80 else "simple"


def get_chat_model_for_tokens(required_input_tokens: int, temperature: Optional[float] = None) -> ChatOllama:
    """Chat model whose context window is sized to the assembled prompt."""
    needed = required_input_tokens + config.OUTPUT_TOKEN_RESERVE
    return get_chat_model(temperature=temperature, num_ctx=_fit_ctx(needed))


def get_routed_chat_model(question: str) -> ChatOllama:
    """Backwards-compatible entry point; sizes the window to the question."""
    from app.tokens.budget import estimate_tokens

    return get_chat_model_for_tokens(estimate_tokens(question))

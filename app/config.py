"""Application configuration loaded from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")


def _path(key: str, default: str) -> Path:
    raw = os.getenv(key, default)
    p = Path(raw)
    return p if p.is_absolute() else (_PROJECT_ROOT / p).resolve()


class Config:
    PROJECT_ROOT: Path = _PROJECT_ROOT
    CORPUS_PATH: Path = _path(
        "CORPUS_PATH",
        str(_PROJECT_ROOT.parent / "sample_app_eq"),
    )
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    CHAT_MODEL: str = os.getenv("CHAT_MODEL", "llama3.1:8b")
    EMBED_MODEL: str = os.getenv("EMBED_MODEL", "nomic-embed-text")
    CHROMA_PATH: Path = _path("CHROMA_PATH", "./data/chroma")
    MAX_CONTEXT_TOKENS: int = int(os.getenv("MAX_CONTEXT_TOKENS", "8192"))
    OUTPUT_TOKEN_RESERVE: int = int(os.getenv("OUTPUT_TOKEN_RESERVE", "1024"))
    CHUNK_SIZE_TOKENS: int = int(os.getenv("CHUNK_SIZE_TOKENS", "512"))
    CHUNK_OVERLAP_TOKENS: int = int(os.getenv("CHUNK_OVERLAP_TOKENS", "50"))
    MAX_AGENT_STEPS: int = int(os.getenv("MAX_AGENT_STEPS", "8"))
    DRAFTS_DIR: Path = _PROJECT_ROOT / "drafts"
    AUDIT_DB_PATH: Path = _PROJECT_ROOT / "data" / "audit.sqlite"
    CHROMA_COLLECTION: str = "equity_sdk_docs"

    # Retrieval tuning
    TOP_K: int = int(os.getenv("TOP_K", "8"))
    FETCH_K: int = int(os.getenv("FETCH_K", "20"))
    MAX_CHUNKS_PER_SOURCE: int = int(os.getenv("MAX_CHUNKS_PER_SOURCE", "3"))
    # Minimum cosine similarity of the best chunk for an answer to be attempted.
    # Below this the Ask pipeline returns an explicit "insufficient context"
    # response instead of inviting the LLM to summarise weakly-related chunks.
    # Tuned for nomic-embed-text on this corpus: in-domain questions score
    # ~0.54-0.59, off-domain ~0.40-0.50, so 0.45 catches off-domain while
    # leaving a safe margin below the lowest observed in-domain score.
    RELEVANCE_MIN_SIMILARITY: float = float(os.getenv("RELEVANCE_MIN_SIMILARITY", "0.45"))

    # LLM generation
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    AGENT_TEMPERATURE: float = float(os.getenv("AGENT_TEMPERATURE", "0.3"))
    OLLAMA_TIMEOUT: float = float(os.getenv("OLLAMA_TIMEOUT", "120"))
    OLLAMA_MAX_RETRIES: int = int(os.getenv("OLLAMA_MAX_RETRIES", "2"))

    # Input safety caps
    MAX_INPUT_CHARS: int = int(os.getenv("MAX_INPUT_CHARS", "4000"))

    # Tokenizer used for budget accounting (tiktoken encoding name)
    TIKTOKEN_ENCODING: str = os.getenv("TIKTOKEN_ENCODING", "cl100k_base")


config = Config()

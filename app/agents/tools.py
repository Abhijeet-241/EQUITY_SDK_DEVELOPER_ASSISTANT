"""Read-only corpus tools + draft writer (drafts/ only)."""

import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.tools import tool

from app.config import config
from app.ingestion.loader import is_safe_corpus_file, resolve_within_corpus
from app.rag.retriever import get_retriever

logger = logging.getLogger(__name__)

# Bound tool inputs so a runaway model cannot exhaust memory or the regex engine.
MAX_QUERY_LEN = 1_000
MAX_GREP_MATCHES = 30
MAX_READ_LINES = 400
MAX_DRAFT_BODY = 50_000

_pending_draft: dict = {}


def _safe_corpus_path(relative_path: str) -> Path:
    """Resolve a corpus-relative path with traversal + denylist enforcement."""
    return resolve_within_corpus(relative_path)


def get_pending_draft() -> dict:
    return dict(_pending_draft)


def clear_pending_draft() -> None:
    _pending_draft.clear()


def set_pending_draft(title: str, body: str, path: Path) -> None:
    _pending_draft.clear()
    _pending_draft.update(
        {
            "title": title,
            "body": body,
            "path": str(path),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    )


@tool
def search_knowledge_base(query: str) -> str:
    """Search indexed Equity SDK documentation by semantic meaning. Use for architecture, setup, testing, agentic dev questions."""
    query = (query or "").strip()[:MAX_QUERY_LEN]
    if not query:
        return "Empty query."
    try:
        chunks = get_retriever().retrieve(query, top_k=5)
        if not chunks:
            return "No results found in knowledge base."
        lines = []
        for c in chunks:
            lines.append(f"--- {c.source} (score={c.score:.3f}) ---\n{c.text[:1500]}")
        return "\n\n".join(lines)
    except Exception as e:  # surfaced to the model as an observation, not a crash
        logger.warning("search_knowledge_base failed: %s", e)
        return f"Search failed: {e}"


@tool
def grep_corpus(pattern: str, glob: str = "*.md") -> str:
    """Search markdown files in corpus for regex pattern. Returns matching file paths and line snippets."""
    pattern = (pattern or "").strip()[:MAX_QUERY_LEN]
    if not pattern:
        return "Empty pattern."
    try:
        regex = re.compile(pattern, re.IGNORECASE)
    except re.error as e:
        return f"Invalid regex: {e}"
    corpus = config.CORPUS_PATH.resolve()
    matches: list = []
    for path in corpus.rglob(glob):
        if not path.is_file() or not is_safe_corpus_file(path):
            continue
        try:
            rel = path.relative_to(corpus)
            text = path.read_text(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            continue
        for i, line in enumerate(text.splitlines(), start=1):
            # re.search on a single line bounds backtracking exposure (no
            # unbounded multi-line input fed to a user-supplied regex).
            if regex.search(line):
                matches.append(f"{rel}:{i}: {line.strip()[:200]}")
                if len(matches) >= MAX_GREP_MATCHES:
                    break
        if len(matches) >= MAX_GREP_MATCHES:
            break
    if not matches:
        return f"No matches for pattern '{pattern}'"
    return "\n".join(matches[:MAX_GREP_MATCHES])


@tool
def read_file(relative_path: str, max_lines: int = 120) -> str:
    """Read lines from a file under the corpus (read-only). Example: README.md or docs/architecture/overview.md"""
    max_lines = max(1, min(int(max_lines or 120), MAX_READ_LINES))
    try:
        path = _safe_corpus_path(relative_path)
        if not path.is_file():
            return f"File not found: {relative_path}"
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        content = "\n".join(lines[:max_lines])
        if len(lines) > max_lines:
            content += f"\n\n... truncated ({len(lines) - max_lines} more lines)"
        return content
    except ValueError as e:  # policy denial or traversal attempt
        logger.info("read_file denied: %s", e)
        return str(e)
    except OSError as e:
        return f"Read error: {e}"


@tool
def list_directory(relative_path: str = ".") -> str:
    """List files and directories under a corpus path (read-only)."""
    try:
        path = _safe_corpus_path(relative_path)
        if not path.is_dir():
            return f"Not a directory: {relative_path}"
        entries = [e for e in sorted(path.iterdir()) if is_safe_corpus_file(e)][:50]
        lines = []
        for e in entries:
            kind = "dir" if e.is_dir() else "file"
            try:
                rel = e.relative_to(config.CORPUS_PATH)
            except ValueError:
                rel = e.name
            lines.append(f"[{kind}] {rel}")
        return "\n".join(lines) if lines else "(empty)"
    except ValueError as e:
        return str(e)


@tool
def draft_markdown(title: str, body: str) -> str:
    """
    Stage a markdown draft for human approval. Does NOT write until approved in UI.
    Use for onboarding lists, MR descriptions, task plans.
    """
    title = (title or "Untitled").strip()[:200]
    body = (body or "")[:MAX_DRAFT_BODY]
    config.DRAFTS_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", title.lower()).strip("-")[:50] or "draft"
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = config.DRAFTS_DIR / f"{ts}_{slug}.md"
    set_pending_draft(title, body, path)
    return (
        f"PENDING_APPROVAL: Draft '{title}' staged ({len(body)} chars). "
        "User must approve in the Do tab before file is saved."
    )


ALL_TOOLS = [
    search_knowledge_base,
    grep_corpus,
    read_file,
    list_directory,
    draft_markdown,
]

TOOL_MAP = {t.name: t for t in ALL_TOOLS}

"""Read-only corpus loader with allowlist paths.

This module is the single source of truth for what the assistant is allowed to
touch on disk. Both the indexer (build time) and the agent tools (run time)
import :func:`is_safe_corpus_file` / :func:`resolve_within_corpus` so a secret
that is excluded from the index can never be reached through a tool either.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional

from app.config import config

# Exact filenames that must never be read or indexed (secrets / credentials).
DENY_PATTERNS = {
    "local.properties",
    ".env",
    ".env.local",
    "google-services.json",
    "secrets.properties",
    "keystore.properties",
    "gradle.properties",
    "id_rsa",
    "id_ed25519",
    ".npmrc",
    ".netrc",
}
# Suffixes that are either secrets or binary blobs we never want in context.
DENY_SUFFIXES = {
    ".keystore", ".jks", ".p12", ".pem", ".key", ".pfx", ".cer", ".crt",
    ".apk", ".aab", ".class", ".so", ".dylib", ".jar",
    ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip",
}
# Directory names that are never traversed (build output, VCS, secret stores).
DENY_DIRS = {"build", ".gradle", ".idea", ".git", "node_modules", "__pycache__", ".venv"}
# Substrings in a filename that strongly indicate a credential.
DENY_NAME_SUBSTRINGS = ("secret", "credential", "password", "token", "private_key")


@dataclass
class Document:
    relative_path: str
    content: str
    title: str


def is_safe_corpus_file(path: Path) -> bool:
    """Return True if ``path`` is allowed to be read/indexed.

    Centralised denylist used by both indexing and the live agent tools.
    """
    name = path.name
    lower = name.lower()
    if name in DENY_PATTERNS:
        return False
    if any(lower.endswith(s) for s in DENY_SUFFIXES):
        return False
    if any(sub in lower for sub in DENY_NAME_SUBSTRINGS):
        return False
    if DENY_DIRS.intersection(path.parts):
        return False
    return True


def resolve_within_corpus(relative_path: str, corpus: Optional[Path] = None) -> Path:
    """Resolve ``relative_path`` and guarantee it stays inside the corpus.

    Uses real path containment (``is_relative_to`` on resolved paths) rather
    than string-prefix matching, which is vulnerable to sibling-prefix escapes
    (e.g. ``/corpus`` vs ``/corpus-evil``) and to ``..`` traversal.
    """
    base = (corpus or config.CORPUS_PATH).resolve()
    rel = relative_path.strip().lstrip("/").replace("\0", "")
    target = (base / rel).resolve()
    if target != base and not target.is_relative_to(base):
        raise ValueError(f"Path escapes corpus boundary: {relative_path!r}")
    if target.is_file() and not is_safe_corpus_file(target):
        raise ValueError(f"Access to this file is denied by policy: {relative_path!r}")
    return target


# Backwards-compatible alias retained for any external callers.
def _is_denied(path: Path) -> bool:
    return not is_safe_corpus_file(path)


def _collect_allowlist_files(corpus: Path) -> List[Path]:
    """Collect files matching the plan allowlist."""
    files: List[Path] = []

    singles = [
        "README.md",
        "AGENTS.md",
        "CLAUDE.md",
        "CONTRIBUTING.md",
        "docs/architecture/overview.md",
        "docs/AGENTIC_DEVELOPMENT.md",
        "docs/SKILLS_DEEP_DIVE.md",
        "docs/instructions.md",
    ]
    for rel in singles:
        p = corpus / rel
        if p.is_file() and not _is_denied(p):
            files.append(p)

    globs = [
        "docs/decisions/*.md",
        ".foundry/casts/*.md",
        "equity_sdk/docs/*.md",
        "docs/ai-master-learning/*.md",
    ]
    for pattern in globs:
        for p in corpus.glob(pattern):
            if p.is_file() and not _is_denied(p):
                files.append(p)

    # Dedupe and sort
    seen = set()
    unique: List[Path] = []
    for p in sorted(files):
        key = str(p.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def load_documents(corpus_path: Optional[Path] = None) -> List[Document]:
    corpus = corpus_path or config.CORPUS_PATH
    if not corpus.exists():
        raise FileNotFoundError(f"Corpus not found: {corpus}")

    docs: List[Document] = []
    for path in _collect_allowlist_files(corpus):
        try:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not text:
            continue
        rel = str(path.relative_to(corpus))
        title = path.stem.replace("_", " ").replace("-", " ").title()
        docs.append(Document(relative_path=rel, content=text, title=title))
    return docs


def iter_documents(corpus_path: Optional[Path] = None) -> Iterator[Document]:
    for doc in load_documents(corpus_path):
        yield doc

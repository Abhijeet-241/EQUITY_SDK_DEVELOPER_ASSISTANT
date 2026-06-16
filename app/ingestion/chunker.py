"""Markdown-structure-aware, token-bounded chunking.

Splitting on heading boundaries (instead of raw character offsets) keeps a
section's prose, code blocks and command examples together, which materially
improves both retrieval relevance and citation faithfulness. Oversized sections
fall back to a line/paragraph splitter that never cuts inside a fenced code
block.
"""

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from app.config import config
from app.tokens.budget import estimate_tokens

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_FENCE_RE = re.compile(r"^\s*```")


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: str
    title: str
    chunk_index: int


def _split_into_sections(content: str) -> List[Tuple[str, str]]:
    """Split markdown into (heading_path, body) sections at heading lines.

    Headings inside fenced code blocks are ignored so we never split a code
    sample. The heading path (e.g. "Setup > Build flavors") is carried so it can
    be prepended to each chunk for context.
    """
    lines = content.splitlines()
    sections: List[Tuple[str, List[str]]] = []
    heading_stack: List[Tuple[int, str]] = []
    current_path = ""
    current: List[str] = []
    in_fence = False

    def path_str() -> str:
        return " > ".join(h for _, h in heading_stack)

    for line in lines:
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            current.append(line)
            continue
        m = _HEADING_RE.match(line) if not in_fence else None
        if m:
            if current:
                sections.append((current_path, current))
                current = []
            level = len(m.group(1))
            heading = m.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, heading))
            current_path = path_str()
            current.append(line)
        else:
            current.append(line)
    if current:
        sections.append((current_path, current))
    return [(path, "\n".join(body).strip()) for path, body in sections if "\n".join(body).strip()]


def _split_oversized(body: str, max_tokens: int, overlap_tokens: int) -> List[str]:
    """Split a too-large section by lines without breaking fenced code blocks."""
    lines = body.splitlines()
    parts: List[str] = []
    buf: List[str] = []
    buf_tokens = 0
    in_fence = False

    def flush():
        nonlocal buf, buf_tokens
        if buf:
            parts.append("\n".join(buf).strip())
            buf = []
            buf_tokens = 0

    for line in lines:
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        line_tokens = estimate_tokens(line) + 1
        if buf_tokens + line_tokens > max_tokens and buf and not in_fence:
            flush()
        buf.append(line)
        buf_tokens += line_tokens
    flush()

    # Token-based overlap: prepend the tail of each part to the next.
    if overlap_tokens > 0 and len(parts) > 1:
        overlapped = [parts[0]]
        for i in range(1, len(parts)):
            prev_tail = parts[i - 1].splitlines()[-3:]
            overlapped.append("\n".join(prev_tail + [parts[i]]).strip())
        return overlapped
    return parts


def chunk_document(
    content: str,
    source: str,
    title: str,
    chunk_size_tokens: Optional[int] = None,
    overlap_tokens: Optional[int] = None,
) -> List[Chunk]:
    size = chunk_size_tokens or config.CHUNK_SIZE_TOKENS
    overlap = overlap_tokens or config.CHUNK_OVERLAP_TOKENS

    pieces: List[str] = []
    buffer = ""
    buffer_tokens = 0

    for heading_path, body in _split_into_sections(content):
        prefix = f"[{heading_path}]\n" if heading_path else ""
        section = prefix + body
        section_tokens = estimate_tokens(section)

        if section_tokens > size:
            # Emit whatever is buffered, then split the large section.
            if buffer:
                pieces.append(buffer)
                buffer, buffer_tokens = "", 0
            for sub in _split_oversized(body, size, overlap):
                pieces.append((prefix + sub).strip())
            continue

        if buffer_tokens + section_tokens > size and buffer:
            pieces.append(buffer)
            buffer, buffer_tokens = "", 0
        buffer = (buffer + "\n\n" + section).strip() if buffer else section
        buffer_tokens += section_tokens

    if buffer:
        pieces.append(buffer)

    result: List[Chunk] = []
    for i, part in enumerate(p.strip() for p in pieces):
        if not part:
            continue
        result.append(
            Chunk(
                text=part,
                source=source,
                chunk_id=f"{source}#chunk{i}",
                title=title,
                chunk_index=i,
            )
        )
    return result


def chunk_all_documents(documents: list) -> List[Chunk]:
    all_chunks: List[Chunk] = []
    for doc in documents:
        all_chunks.extend(chunk_document(doc.content, doc.relative_path, doc.title))
    return all_chunks

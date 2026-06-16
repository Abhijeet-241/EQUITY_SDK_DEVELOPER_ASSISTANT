"""Hybrid vector + BM25 retrieval with reciprocal-rank fusion.

The retriever is expensive to build (it pulls every chunk out of Chroma to seed
the in-memory BM25 index), so a process-wide singleton is cached and only
rebuilt when the underlying index changes. Call :func:`reset_retriever_cache`
after re-indexing.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from rank_bm25 import BM25Okapi

from app.config import config
from app.ingestion.indexer import get_chroma_client
from app.models.ollama_client import get_embeddings
from app.tokens.budget import estimate_tokens

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> List[str]:
    """Lowercase word tokenizer shared by BM25 indexing and querying."""
    return _WORD_RE.findall(text.lower())


@dataclass
class RetrievedChunk:
    text: str
    source: str
    title: str
    score: float          # fused ranking score (RRF) or fallback vector score
    rank: int
    similarity: float = 0.0   # raw cosine similarity in [0,1]; 0 if BM25-only


class HybridRetriever:
    """Chroma semantic search fused with BM25 via reciprocal rank fusion."""

    def __init__(
        self,
        top_k: Optional[int] = None,
        fetch_k: Optional[int] = None,
        max_per_source: Optional[int] = None,
    ):
        self.top_k = top_k or config.TOP_K
        self.fetch_k = fetch_k or config.FETCH_K
        self.max_per_source = max_per_source or config.MAX_CHUNKS_PER_SOURCE
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_docs: List[dict] = []
        self._load_bm25_corpus()

    # ----- index loading -------------------------------------------------
    def _load_bm25_corpus(self) -> None:
        try:
            client = get_chroma_client()
            col = client.get_collection(config.CHROMA_COLLECTION)
            data = col.get(include=["documents", "metadatas"])
        except Exception as e:
            logger.warning("BM25 corpus load skipped (no index?): %s", e)
            return
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []
        self._bm25_docs = [
            {"text": d, "source": (m or {}).get("source", ""), "title": (m or {}).get("title", "")}
            for d, m in zip(docs, metas)
        ]
        if self._bm25_docs:
            tokenized = [_tokenize(d["text"]) for d in self._bm25_docs]
            self._bm25 = BM25Okapi(tokenized)
            logger.info("BM25 index built over %d chunks", len(self._bm25_docs))

    @staticmethod
    def _key(c: "RetrievedChunk | dict") -> str:
        if isinstance(c, dict):
            return c["source"] + "||" + c["text"][:80]
        return c.source + "||" + c.text[:80]

    # ----- individual retrievers -----------------------------------------
    def _vector_search(self, query: str, k: int) -> List[RetrievedChunk]:
        embeddings = get_embeddings()
        query_vec = embeddings.embed_query(query)
        client = get_chroma_client()
        col = client.get_collection(config.CHROMA_COLLECTION)
        count = col.count() or 1
        results = col.query(
            query_embeddings=[query_vec],
            n_results=min(k, count),
            include=["documents", "metadatas", "distances"],
        )
        chunks: List[RetrievedChunk] = []
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]
        for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists)):
            meta = meta or {}
            # cosine distance -> similarity, clamped to [0, 1]
            sim = max(0.0, min(1.0, 1.0 - float(dist))) if dist is not None else 0.0
            chunks.append(
                RetrievedChunk(
                    text=doc,
                    source=meta.get("source", "unknown"),
                    title=meta.get("title", ""),
                    score=sim,
                    rank=i + 1,
                    similarity=sim,
                )
            )
        return chunks

    def _bm25_search(self, query: str, k: int) -> List[RetrievedChunk]:
        if not self._bm25 or not self._bm25_docs:
            return []
        tokens = _tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]
        chunks: List[RetrievedChunk] = []
        for rank, (idx, score) in enumerate(ranked):
            if score <= 0:
                continue
            d = self._bm25_docs[idx]
            chunks.append(
                RetrievedChunk(
                    text=d["text"], source=d["source"], title=d["title"],
                    score=float(score), rank=rank + 1,
                )
            )
        return chunks

    # ----- fusion + diversity --------------------------------------------
    def _rrf_fuse(
        self,
        vector_results: List[RetrievedChunk],
        bm25_results: List[RetrievedChunk],
        k: int = 60,
    ) -> List[RetrievedChunk]:
        scores: dict = {}
        data: dict = {}
        sims: dict = {}
        for rank, c in enumerate(vector_results):
            key = self._key(c)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
            data[key] = c
            sims[key] = max(sims.get(key, 0.0), c.similarity)
        for rank, c in enumerate(bm25_results):
            key = self._key(c)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
            data.setdefault(key, c)
        fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        result: List[RetrievedChunk] = []
        for i, (key, score) in enumerate(fused):
            c = data[key]
            result.append(
                RetrievedChunk(
                    text=c.text, source=c.source, title=c.title,
                    score=score, rank=i + 1, similarity=sims.get(key, 0.0),
                )
            )
        return result

    def _diversify(self, chunks: List[RetrievedChunk], k: int) -> List[RetrievedChunk]:
        """Cap chunks per source so one doc cannot crowd out the answer."""
        per_source: dict = {}
        kept: List[RetrievedChunk] = []
        overflow: List[RetrievedChunk] = []
        for c in chunks:
            if per_source.get(c.source, 0) < self.max_per_source:
                per_source[c.source] = per_source.get(c.source, 0) + 1
                kept.append(c)
            else:
                overflow.append(c)
            if len(kept) >= k:
                break
        # Backfill from overflow if diversity left us short.
        if len(kept) < k:
            kept.extend(overflow[: k - len(kept)])
        for i, c in enumerate(kept):
            c.rank = i + 1
        return kept

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RetrievedChunk]:
        k = top_k or self.top_k
        fetch = max(self.fetch_k, k)
        vector = self._vector_search(query, fetch)
        bm25 = self._bm25_search(query, fetch)
        fused = self._rrf_fuse(vector, bm25) if bm25 else vector
        return self._diversify(fused, k)


# --------------------------------------------------------------------------
# Cached singleton — rebuilt only when the index version changes.
# --------------------------------------------------------------------------
_cached_retriever: Optional[HybridRetriever] = None
_cached_signature: Optional[Tuple] = None


def _index_signature() -> Tuple:
    """Cheap fingerprint of the current index so we know when to rebuild."""
    try:
        from app.ingestion.indexer import get_index_stats

        stats = get_index_stats()
        return (stats.get("chunk_count", 0), stats.get("indexed_at"))
    except Exception:
        return (0, None)


def get_retriever() -> HybridRetriever:
    """Return a process-wide retriever, rebuilding only if the index changed."""
    global _cached_retriever, _cached_signature
    sig = _index_signature()
    if _cached_retriever is None or sig != _cached_signature:
        logger.info("Building retriever (index signature=%s)", sig)
        _cached_retriever = HybridRetriever()
        _cached_signature = sig
    return _cached_retriever


def reset_retriever_cache() -> None:
    """Invalidate the cached retriever (call after re-indexing)."""
    global _cached_retriever, _cached_signature
    _cached_retriever = None
    _cached_signature = None


# --------------------------------------------------------------------------
# Context assembly
# --------------------------------------------------------------------------
def format_context_with_citations(chunks: List[RetrievedChunk]) -> Tuple[str, List[dict]]:
    """Build numbered context block and parallel source list."""
    parts: List[str] = []
    sources: List[dict] = []
    for i, c in enumerate(chunks, start=1):
        parts.append(f"[{i}] Source: {c.source}\n{c.text}")
        sources.append(
            {
                "index": i,
                "source": c.source,
                "title": c.title,
                "score": round(c.score, 4),
                "similarity": round(c.similarity, 4),
            }
        )
    return "\n\n---\n\n".join(parts), sources


def retrieve_for_question(
    query: str, max_context_tokens: int
) -> Tuple[str, List[dict], List[RetrievedChunk]]:
    """Retrieve and pack chunks into the token budget, preserving rank order."""
    retriever = get_retriever()
    chunks = retriever.retrieve(query)

    # Pack by accumulating real token cost in rank order (no fragile membership
    # check, and never silently drops the top chunk).
    selected: List[RetrievedChunk] = []
    used = 0
    for c in chunks:
        cost = estimate_tokens(c.text)
        if selected and used + cost > max_context_tokens:
            break
        selected.append(c)
        used += cost
    if not selected and chunks:
        selected = chunks[:1]

    context, sources = format_context_with_citations(selected)
    return context, sources, selected

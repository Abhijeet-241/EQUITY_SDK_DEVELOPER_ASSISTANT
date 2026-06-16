"""Embed chunks and persist to ChromaDB."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import chromadb

from app.config import config
from app.ingestion.chunker import chunk_all_documents
from app.ingestion.loader import load_documents
from app.models.ollama_client import get_embeddings


def get_chroma_client() -> chromadb.PersistentClient:
    config.CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(config.CHROMA_PATH))


def get_or_create_collection(client: chromadb.PersistentClient):
    return client.get_or_create_collection(
        name=config.CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


def index_corpus(corpus_path: Optional[Path] = None, batch_size: int = 32) -> dict:
    """Load, chunk, embed, and upsert all documents. Returns stats dict."""
    corpus = corpus_path or config.CORPUS_PATH
    documents = load_documents(corpus)
    chunks = chunk_all_documents(documents)

    if not chunks:
        return {"documents": 0, "chunks": 0, "error": "No documents found"}

    client = get_chroma_client()
    try:
        client.delete_collection(config.CHROMA_COLLECTION)
    except Exception:
        pass
    collection = get_or_create_collection(client)

    embeddings_model = get_embeddings()
    ids: list = []
    texts: list = []
    metadatas: list = []
    embeddings: list = []

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        batch_texts = [c.text for c in batch]
        batch_embeddings = embeddings_model.embed_documents(batch_texts)

        for c, emb in zip(batch, batch_embeddings):
            ids.append(c.chunk_id)
            texts.append(c.text)
            metadatas.append(
                {
                    "source": c.source,
                    "title": c.title,
                    "chunk_index": c.chunk_index,
                }
            )
            embeddings.append(emb)

        collection.add(
            ids=ids[-len(batch) :],
            documents=texts[-len(batch) :],
            metadatas=metadatas[-len(batch) :],
            embeddings=embeddings[-len(batch) :],
        )

    meta_path = config.CHROMA_PATH / "index_meta.json"
    meta = {
        "indexed_at": datetime.now(timezone.utc).isoformat(),
        "corpus_path": str(corpus),
        "document_count": len(documents),
        "chunk_count": len(chunks),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Invalidate the cached retriever so the next query rebuilds BM25 over the
    # freshly written index (local import avoids an import cycle).
    try:
        from app.rag.retriever import reset_retriever_cache

        reset_retriever_cache()
    except Exception:
        pass

    return {
        "documents": len(documents),
        "chunks": len(chunks),
        "indexed_at": meta["indexed_at"],
    }


def get_index_stats() -> dict:
    if not config.CHROMA_PATH.exists():
        return {"chunk_count": 0, "indexed_at": None}
    meta_path = config.CHROMA_PATH / "index_meta.json"
    meta = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    try:
        client = get_chroma_client()
        col = client.get_collection(config.CHROMA_COLLECTION)
        count = col.count()
    except Exception:
        count = 0
    return {
        "chunk_count": count,
        "indexed_at": meta.get("indexed_at"),
        "document_count": meta.get("document_count"),
    }

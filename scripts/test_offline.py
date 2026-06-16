#!/usr/bin/env python3
"""Offline checks without Ollama (corpus load, chunking, tools)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agents.tools import grep_corpus, list_directory, read_file
from app.ingestion.chunker import chunk_all_documents
from app.ingestion.loader import load_documents


def main() -> int:
    print("Offline tests (no Ollama required)\n")
    docs = load_documents()
    chunks = chunk_all_documents(docs)
    print(f"OK: {len(docs)} documents, {len(chunks)} chunks")
    assert len(docs) >= 10, "Expected at least 10 documents"
    assert len(chunks) >= 50, "Expected at least 50 chunks"

    readme = read_file.invoke({"relative_path": "README.md", "max_lines": 5})
    assert "Equity SDK" in readme, "read_file failed"
    print("OK: read_file README.md")

    listing = list_directory.invoke({"relative_path": "docs"})
    assert "architecture" in listing or "AGENTIC" in listing or "file" in listing
    print("OK: list_directory docs/")

    grep = grep_corpus.invoke({"pattern": "Dagger", "glob": "*.md"})
    assert "Dagger" in grep or "dagger" in grep.lower()
    print("OK: grep_corpus Dagger")

    print("\nAll offline tests passed.")
    print("Next: install Ollama, pull models, run index_corpus.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())

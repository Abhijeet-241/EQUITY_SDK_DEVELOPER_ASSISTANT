#!/usr/bin/env python3
"""Rebuild Chroma index from sample_app_eq corpus (read-only)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion.indexer import index_corpus


def main() -> int:
    print("Indexing corpus (read-only)...")
    stats = index_corpus()
    if stats.get("error"):
        print(f"ERROR: {stats['error']}")
        return 1
    print(f"Documents: {stats['documents']}")
    print(f"Chunks:    {stats['chunks']}")
    print(f"Indexed:   {stats.get('indexed_at', 'n/a')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

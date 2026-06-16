#!/usr/bin/env python3
"""Verify Ollama, models, corpus path, and optional Chroma index."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import urllib.error
import urllib.request

from app.config import config


def check_corpus() -> bool:
    if not config.CORPUS_PATH.exists():
        print(f"FAIL: CORPUS_PATH does not exist: {config.CORPUS_PATH}")
        return False
    if not config.CORPUS_PATH.is_dir():
        print(f"FAIL: CORPUS_PATH is not a directory: {config.CORPUS_PATH}")
        return False
    readme = config.CORPUS_PATH / "README.md"
    if not readme.exists():
        print(f"WARN: README.md not found at {readme}")
    print(f"OK: CORPUS_PATH = {config.CORPUS_PATH}")
    return True


def check_ollama() -> bool:
    url = f"{config.OLLAMA_BASE_URL.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            data = resp.read()
    except (urllib.error.URLError, TimeoutError) as e:
        print(f"FAIL: Ollama not reachable at {config.OLLAMA_BASE_URL}: {e}")
        print("     Start Ollama: ollama serve")
        return False

    import json

    tags = json.loads(data).get("models", [])
    names = {m.get("name", "").split(":")[0] for m in tags}
    full_names = {m.get("name", "") for m in tags}

    chat_ok = any(
        config.CHAT_MODEL.split(":")[0] in n or n.startswith(config.CHAT_MODEL.split(":")[0])
        for n in list(names) + list(full_names)
    )
    embed_ok = any(
        config.EMBED_MODEL in n for n in list(names) + list(full_names)
    )

    if not chat_ok:
        print(f"FAIL: Chat model '{config.CHAT_MODEL}' not found. Run: ollama pull {config.CHAT_MODEL}")
        return False
    if not embed_ok:
        print(f"FAIL: Embed model '{config.EMBED_MODEL}' not found. Run: ollama pull {config.EMBED_MODEL}")
        return False

    print(f"OK: Ollama at {config.OLLAMA_BASE_URL}")
    print(f"OK: Chat model {config.CHAT_MODEL}, embed model {config.EMBED_MODEL}")
    return True


def check_chroma() -> bool:
    try:
        import chromadb
    except ImportError:
        print("WARN: chromadb not installed — run pip install -r requirements.txt")
        return True

    if not config.CHROMA_PATH.exists():
        print("WARN: Chroma index missing — run: python scripts/index_corpus.py")
        return True

    client = chromadb.PersistentClient(path=str(config.CHROMA_PATH))
    try:
        col = client.get_collection(config.CHROMA_COLLECTION)
        count = col.count()
        if count == 0:
            print("WARN: Chroma collection empty — run: python scripts/index_corpus.py")
        else:
            print(f"OK: Chroma index has {count} chunks")
    except Exception:
        print("WARN: Chroma collection not found — run: python scripts/index_corpus.py")
    return True


def main() -> int:
    print("Equity SDK Dev Assistant — setup verification\n")
    ok = check_corpus() and check_ollama() and check_chroma()
    print()
    if ok:
        print("Setup OK. Next: python scripts/index_corpus.py && streamlit run app/main.py")
        return 0
    print("Setup FAILED. Fix issues above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())

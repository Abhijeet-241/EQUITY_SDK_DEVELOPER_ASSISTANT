#!/usr/bin/env python3
"""Retrieval-only eval: check if golden questions retrieve expected doc sources."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag.retriever import HybridRetriever

GOLDEN_PATH = Path(__file__).resolve().parent.parent / "eval" / "golden_questions.json"


def main() -> int:
    if not GOLDEN_PATH.exists():
        print(f"Missing {GOLDEN_PATH}")
        return 1

    questions = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    retriever = HybridRetriever(top_k=5)
    passed = 0
    failed = 0

    print(f"Running retrieval eval on {len(questions)} questions...\n")

    for q in questions:
        qid = q["id"]
        text = q["question"]
        expected = q.get("expected_source_substrings", [])
        chunks = retriever.retrieve(text)
        sources = " ".join(c.source for c in chunks).lower()
        ok = any(exp.lower() in sources for exp in expected)
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        else:
            failed += 1
        found = [c.source for c in chunks[:3]]
        print(f"{status} {qid}: {text[:60]}...")
        if not ok:
            print(f"       Expected one of: {expected}")
            print(f"       Got: {found}")

    print(f"\nResult: {passed}/{len(questions)} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

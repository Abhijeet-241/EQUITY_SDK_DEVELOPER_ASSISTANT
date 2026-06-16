# Equity SDK Developer Assistant

Standalone local app demonstrating **all 13 AI master-learning topics** on the real **sample_app_eq** documentation corpus.

**Important:** This project only **reads** `../sample_app_eq`. It does **not** modify the Android repository.

## Prerequisites

| Requirement | Install |
|-------------|---------|
| Python 3.9+ | `python3 --version` |
| Ollama | [https://ollama.com](https://ollama.com) |
| Models | `ollama pull llama3.1:8b` and `ollama pull nomic-embed-text` |
| RAM | 8 GB+ recommended |

No OpenAI API key required — 100% local.

## Quick start

```bash
cd /Users/abhijeetpal/Desktop/workspace/equity-sdk-dev-assistant
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # edit CORPUS_PATH if needed
python scripts/verify_setup.py
python scripts/index_corpus.py
streamlit run app/main.py
```

Open `http://localhost:8501`

## Modes (Topic 13: Gen AI vs Agentic AI)

| Tab | Mode | Behavior |
|-----|------|----------|
| **Ask** | Generative + RAG | Retrieves docs, answers with citations. No tools, no writes. |
| **Do** | Agentic AI | LangGraph agent calls tools, stages drafts for **human approval**. |

## 13 topics — where they appear in this app

| # | Topic | Implementation |
|---|--------|----------------|
| 1 | Tokens | `app/tokens/budget.py` — estimate, budget, UI breakdown |
| 2 | Embeddings | Ollama `nomic-embed-text` in indexer + retriever |
| 3 | RAG | `app/rag/chain.py` — retrieve → prompt → generate |
| 4 | Vector DB | ChromaDB at `./data/chroma` |
| 5 | Context window | Token budget, history trim, chunk limits |
| 6 | LangChain | LCEL Ask chain; LangGraph Do agent |
| 7 | LLM | Ollama `llama3.1:8b` via ChatOllama |
| 8 | Models | `.env` model registry + query router stub |
| 9 | Open-source models | Entire stack local (Ollama) |
| 10 | Agents | ReAct-style loop in LangGraph |
| 11 | AI agents | Tools: search, grep, read, list, draft |
| 12 | Agentic AI | Human approve/reject + SQLite audit log |
| 13 | Gen vs Agentic | Separate Streamlit tabs |

## VP demo script (5 minutes)

1. **Sidebar** — show chunk count, models, re-index button  
2. **Ask:** “What is equity_sdk vs app?” — show citations + token breakdown  
3. **Ask:** “What is /android-dev?” — cites AGENTIC_DEVELOPMENT.md  
4. **Do:** “Draft onboarding reading list for new devs” — show agent trace  
5. **Approve draft** — show file in `drafts/` and audit log entry  
6. State: **zero changes** to `sample_app_eq`

## Project layout

```
equity-sdk-dev-assistant/
├── app/
│   ├── main.py           # Streamlit UI
│   ├── ingestion/        # load, chunk, index
│   ├── rag/              # hybrid retrieval + Ask chain
│   ├── agents/           # LangGraph + tools
│   ├── tokens/           # token budget
│   ├── models/           # Ollama clients
│   └── audit/            # SQLite audit
├── scripts/
│   ├── verify_setup.py
│   ├── index_corpus.py
│   └── run_eval.py
├── eval/golden_questions.json
├── data/                 # gitignored — Chroma + audit
└── drafts/               # gitignored — approved drafts only
```

## Verification

**Without Ollama** (corpus + tools only):

```bash
python scripts/test_offline.py      # 43 docs, 185 chunks, grep/read tools
```

**With Ollama running:**

```bash
python scripts/verify_setup.py
python scripts/index_corpus.py      # expect 180+ chunks
python scripts/run_eval.py          # retrieval eval on golden questions
streamlit run app/main.py
```

Install Ollama from [ollama.com](https://ollama.com) if `which ollama` returns nothing.

Confirm Android repo untouched:

```bash
cd ../sample_app_eq && git status   # should show no changes from this project
```

## Configuration (.env)

| Variable | Default |
|----------|---------|
| CORPUS_PATH | ../sample_app_eq |
| CHAT_MODEL | llama3.1:8b |
| EMBED_MODEL | nomic-embed-text |
| MAX_CONTEXT_TOKENS | 8192 |

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Ollama not reachable | Run `ollama serve` |
| Model not found | `ollama pull llama3.1:8b` |
| Empty index | `python scripts/index_corpus.py` |
| Slow responses | Normal on CPU; use smaller questions in Ask mode |

## Related docs

Master learning series: `../sample_app_eq/docs/ai-master-learning/`

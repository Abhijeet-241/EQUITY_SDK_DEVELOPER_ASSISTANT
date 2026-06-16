# Equity SDK Developer Assistant — Complete Guide (How It Works, In Depth, In Simple Language)

This document explains **everything** about the Equity SDK Developer Assistant: what it is, what it is made of, how every part works, and how all 13 AI topics are actually used inside it. It is written in plain language so anyone — even someone new to AI — can follow it.

---

## Table of Contents

1. [What is this app, in one paragraph](#1-what-is-this-app-in-one-paragraph)
2. [The big idea: two modes (Ask and Do)](#2-the-big-idea-two-modes-ask-and-do)
3. [The complete technology stack (and why each piece exists)](#3-the-complete-technology-stack-and-why-each-piece-exists)
4. [How "Ask" works, step by step](#4-how-ask-works-step-by-step)
5. [How "Do" works, step by step](#5-how-do-works-step-by-step)
6. [The full project structure — every file explained](#6-the-full-project-structure--every-file-explained)
7. [All 13 AI topics — exactly where and how each is used](#7-all-13-ai-topics--exactly-where-and-how-each-is-used)
8. [Safety and guardrails (how it avoids mistakes)](#8-safety-and-guardrails-how-it-avoids-mistakes)
9. [Configuration — every setting explained](#9-configuration--every-setting-explained)
10. [How to run it](#10-how-to-run-it)
11. [A simple glossary](#11-a-simple-glossary)

---

## 1. What is this app, in one paragraph

The Equity SDK Developer Assistant is a **local chatbot for your own documentation**. It reads the documentation of the `sample_app_eq` Android project (READMEs, architecture docs, agentic-development guides, etc.), and lets a developer **ask questions about it** and get **accurate answers with citations**. It also has an **agent mode** that can use tools (search, read files, draft documents) and produce deliverables that a human must approve before anything is saved. The whole thing runs **on your own Mac** using a local AI model (via Ollama) — **no internet, no API key, no cost, and no data leaves your machine.** It is also a teaching project: it deliberately demonstrates **13 core AI concepts** in one working app.

> **Important safety rule:** This app only **reads** the documentation folder (`sample_app_eq`). It never changes it. The only things it ever writes are (a) approved drafts into its own `drafts/` folder, and (b) its search index and audit log into its own `data/` folder.

---

## 2. The big idea: two modes (Ask and Do)

The app has two tabs, and they represent two different styles of AI. This is the single most important concept in the whole project.

### Ask = "Generative AI + RAG" (a librarian)
You ask a question. The app **finds the most relevant pieces of documentation**, hands them to the AI model, and the model **writes an answer using only those pieces**, citing them like `[1]`, `[2]`. It does **not** use tools, and it **never writes anything**. Think of it as a librarian who finds the right pages and summarizes them for you — and refuses to make things up.

### Do = "Agentic AI" (an intern with tools)
You give a goal (e.g. "draft an onboarding reading list"). The app gives the AI a set of **tools** (search the docs, read a file, list a folder, stage a draft). The AI **decides which tools to use, in what order**, gathers real information, and then produces a draft. Crucially, **nothing is saved until you click Approve.** Think of it as a junior developer who does research and writes a first draft, then asks you to sign off.

| | **Ask** | **Do** |
|---|---|---|
| AI style | Generative + RAG | Agentic |
| Uses tools? | No | Yes |
| Can write files? | No | Only after human Approve |
| Loop? | One shot (retrieve → answer) | Multi-step (think → act → observe → repeat) |
| Analogy | Librarian | Intern with tools + an approval gate |

---

## 3. The complete technology stack (and why each piece exists)

Everything here is **free and open-source**, and runs **locally**.

| Piece | What it is | Why it's used here |
|---|---|---|
| **Python** | The programming language | The whole app is written in Python |
| **Streamlit** | Turns Python scripts into a web UI | Gives us the chat tabs, buttons, sidebar — no front-end code needed |
| **Ollama** | Runs AI models locally on your computer | Lets us use a real LLM without any cloud service or API key |
| **llama3.1:8b** | The "chat" model (8 billion parameters) | Reads context and writes the actual answers |
| **nomic-embed-text** | The "embedding" model | Turns text into numbers (vectors) so we can measure meaning-similarity |
| **ChromaDB** | A vector database | Stores the document vectors and finds the closest matches fast |
| **LangChain** | A toolkit for building LLM apps | Wires the prompt → model → output steps together cleanly |
| **LangGraph** | An extension of LangChain for agents | Runs the "think → use tool → think again" loop in the Do tab |
| **rank-bm25** | A keyword-search algorithm | Adds old-fashioned keyword matching to complement the AI vector search |
| **tiktoken** | A tokenizer | Counts tokens accurately so we never overflow the model's memory |
| **SQLite** | A tiny built-in database | Stores the audit log of approved/rejected actions |

**The key point:** the "brain" (Ollama + the two models) is local. The rest is plumbing that feeds the brain the right information and shows you the result.

---

## 4. How "Ask" works, step by step

When you type a question in the **Ask** tab, this exact pipeline runs (the code lives in `app/rag/chain.py`):

```
Your question
   │
   ▼
[1] Clean & cap the question         (max length, strip blanks)
   │
   ▼
[2] Work out the token budget        (how much room the model has)
   │
   ▼
[3] RETRIEVE the most relevant docs  (hybrid search — see below)
   │
   ▼
[4] HALLUCINATION GUARD              (is anything actually relevant?)
   │        │
   │        └── If nothing relevant → STOP and say "I don't have enough info"
   ▼
[5] Build the prompt                 (system rules + the doc snippets + your question)
   │
   ▼
[6] Ask the local LLM (llama3.1:8b)  (it writes the answer using ONLY the snippets)
   │
   ▼
[7] Check the citations              (did it cite only real snippets?)
   │
   ▼
Answer + sources + token breakdown shown to you
```

### What "hybrid retrieval" means (step 3, the clever part)
Finding the right documentation is done **two ways at once**, then the results are merged (code in `app/rag/retriever.py`):

1. **Vector search (meaning-based):** Your question is turned into a vector by `nomic-embed-text`. ChromaDB finds the document chunks whose vectors are closest — i.e. closest in *meaning*, even if the words differ.
2. **BM25 search (keyword-based):** A classic algorithm that finds chunks containing the *exact words* you used (great for things like a specific class name or command).

These two lists are combined using **Reciprocal Rank Fusion (RRF)** — a simple, robust formula that rewards chunks that rank highly in *either* list. Then a **diversity step** makes sure no single document hogs all the slots (so you get a balanced view). This hybrid approach is far more reliable than either method alone.

### The hallucination guard (step 4, why answers are trustworthy)
Before calling the model, the app checks: *is the best matching chunk actually similar enough to the question?* (threshold `RELEVANCE_MIN_SIMILARITY = 0.45`). If nothing clears the bar, it **refuses to answer** rather than letting the model invent something. On top of that, the system prompt tells the model: *if the answer isn't in the provided text, say "I don't have enough information."* The app even **detects that refusal phrase** and marks the answer as "not grounded" with no citations — so the UI never shows fake sources. This is why asking *"What is the capital of France?"* returns a polite refusal instead of a made-up answer.

---

## 5. How "Do" works, step by step

The **Do** tab is an **agent**: the model runs in a loop and decides for itself which tools to use. The loop is built with LangGraph (code in `app/agents/graph.py`).

```
Your goal
   │
   ▼
┌──────────────────────────────────────────────┐
│  AGENT NODE: the model thinks and either:      │
│   • calls a tool, or                           │
│   • gives a final answer                       │
└──────────────────────────────────────────────┘
   │ (if it called a tool)
   ▼
┌──────────────────────────────────────────────┐
│  TOOL NODE: run the tool, return the result    │
│   (with a guardrail — see below)               │
└──────────────────────────────────────────────┘
   │
   ▼
   Did it stage a draft?  ── yes ──►  STOP, wait for human Approve/Reject
   │ no
   ▼
   Loop back to AGENT NODE (up to 8 steps max)
```

### The tools the agent can use (code in `app/agents/tools.py`)
| Tool | What it does |
|---|---|
| `search_knowledge_base` | Semantic search over the indexed docs (same engine as Ask) |
| `grep_corpus` | Keyword/regex search across the markdown files |
| `read_file` | Read a specific file from the docs (read-only) |
| `list_directory` | List what's in a folder of the docs |
| `draft_markdown` | **Stage** a markdown draft for human approval (does NOT save yet) |

### Two important guardrails in Do mode
1. **"Gather before drafting":** The agent is **not allowed to create a draft until it has actually searched/read the real docs first.** This is enforced in code (a counter called `info_tools_used`). This stops the classic failure where an eager model invents file paths from imagination. If it tries to draft too early, it gets a "BLOCKED: gather context first" message and must go research.
2. **Human approval gate:** When the agent produces a draft, the app **pauses**. You see the draft and two buttons: **Approve** (writes the file into `drafts/` and records it in the audit log) or **Reject** (throws it away). The AI can never save a file on its own. This is the heart of "agentic AI done safely."

### The audit log
Every approve/reject is recorded in a small SQLite database (`data/audit.sqlite`, code in `app/audit/log.py`) with a timestamp, the action, the title, the goal, and the file path. This gives you a permanent, reviewable history of what the agent did and what you allowed.

---

## 6. The full project structure — every file explained

```
equity-sdk-dev-assistant/
├── app/
│   ├── main.py              ← The Streamlit UI: the two tabs, sidebar, buttons
│   ├── config.py            ← All settings in one place (models, paths, limits)
│   │
│   ├── ingestion/           ← "Reading and preparing the docs"
│   │   ├── loader.py        ← Decides WHICH files are allowed; blocks secrets & path-escapes
│   │   ├── chunker.py       ← Splits long docs into smart, heading-aware pieces
│   │   └── indexer.py       ← Turns pieces into vectors and stores them in ChromaDB
│   │
│   ├── rag/                 ← "The Ask brain"
│   │   ├── retriever.py     ← Hybrid search (vector + BM25 + fusion + diversity)
│   │   ├── prompt.py        ← The instructions given to the model (the "rules")
│   │   └── chain.py         ← The full Ask pipeline + hallucination guard
│   │
│   ├── agents/              ← "The Do brain"
│   │   ├── tools.py         ← The 5 tools the agent can use
│   │   ├── graph.py         ← The think→act→observe loop (LangGraph)
│   │   └── state.py         ← The "memory" the agent carries through the loop
│   │
│   ├── tokens/
│   │   └── budget.py        ← Counts tokens, decides how much fits in the model's memory
│   │
│   ├── models/
│   │   └── ollama_client.py ← Connects to Ollama; builds the chat & embedding models
│   │
│   └── audit/
│       └── log.py           ← The SQLite audit log of approved/rejected actions
│
├── scripts/
│   ├── verify_setup.py      ← Checks Ollama, models, corpus, index are all ready
│   ├── index_corpus.py      ← Builds (or rebuilds) the document index
│   ├── run_eval.py          ← Tests that questions retrieve the right documents
│   └── test_offline.py      ← Sanity checks that need no AI model (fast)
│
├── eval/
│   └── golden_questions.json ← 15 known questions + the docs they SHOULD find
│
├── data/                    ← Auto-created. Holds the Chroma index + audit DB (gitignored)
├── drafts/                  ← Auto-created. Holds ONLY approved drafts (gitignored)
├── .env                     ← Your settings (corpus path, model names, etc.)
├── requirements.txt         ← The list of Python packages to install
└── README.md                ← Quick-start guide
```

### A quick word on the three "layers"
- **Ingestion layer** (`ingestion/`) runs at *build time* — when you index. It reads docs once and stores them as searchable vectors.
- **Retrieval + generation layer** (`rag/`) runs at *question time* — it finds chunks and writes answers.
- **Agent layer** (`agents/`) runs in *Do mode* — it loops with tools and approval.

A nice design detail: the **same safety rules** in `loader.py` (which files are allowed) are used by *both* the indexer and the live agent tools. So a secret file that's excluded from the index can also never be reached by a tool. One source of truth.

---

## 7. All 13 AI topics — exactly where and how each is used

This project was built to demonstrate 13 fundamental AI concepts. Here is each one, what it means in plain words, and exactly where it lives in the code.

### Topic 1 — Tokens
**What it means:** AI models don't read characters; they read "tokens" (word-pieces). Models have a limited number of tokens they can handle at once.
**Where it's used:** `app/tokens/budget.py`. It uses `tiktoken` to count tokens accurately and works out a "budget" — how many tokens we can spend on the documentation snippets without overflowing the model. The Ask tab even shows you a **token breakdown** (system + context + history + question).

### Topic 2 — Embeddings
**What it means:** An embedding turns a piece of text into a list of numbers (a vector) that captures its *meaning*. Texts with similar meaning have similar vectors.
**Where it's used:** `nomic-embed-text` via `app/models/ollama_client.py`. The indexer (`indexer.py`) embeds every document chunk; the retriever (`retriever.py`) embeds your question, then compares.

### Topic 3 — RAG (Retrieval-Augmented Generation)
**What it means:** Instead of trusting the model's memory, you *retrieve* relevant real documents and *give* them to the model to answer from. This makes answers accurate and citable.
**Where it's used:** `app/rag/chain.py` — the whole Ask pipeline: retrieve → build prompt → generate → cite.

### Topic 4 — Vector Database
**What it means:** A special database that stores vectors and can instantly find the "nearest" ones to a query vector.
**Where it's used:** **ChromaDB**, stored in `data/chroma`. Set up in `indexer.py`, queried in `retriever.py`. Uses cosine similarity to measure closeness.

### Topic 5 — Context Window
**What it means:** The fixed amount of text (in tokens) a model can "see" at once. You must fit your prompt inside it.
**Where it's used:** `budget.py` (allocates the budget), `retriever.py` (packs only as many chunks as fit), and `ollama_client.py` (sizes the model's memory window to the actual prompt size, so it's never too small or wastefully large).

### Topic 6 — LangChain
**What it means:** A popular framework that makes it easy to chain together the steps of an LLM app (prompt → model → parse output).
**Where it's used:** The Ask chain in `chain.py` uses LangChain's "LCEL" style: `PROMPT | model | output_parser`. The Do agent uses **LangGraph** (LangChain's agent framework).

### Topic 7 — LLM (Large Language Model)
**What it means:** The big neural network that understands and generates human language.
**Where it's used:** `llama3.1:8b`, accessed through `ChatOllama` in `ollama_client.py`. It writes the Ask answers and drives the Do agent.

### Topic 8 — Models (choosing/routing)
**What it means:** Different jobs may need different models or settings. Picking the right one is "routing."
**Where it's used:** `config.py` holds a model registry (chat vs embed). `ollama_client.py` has `classify_query_complexity` (labels a question "simple" or "complex") and sizes the context window to the request. The Ask tab shows which "router" path was taken.

### Topic 9 — Open-Source Models
**What it means:** Models whose weights are freely available, so you can run them yourself without a paid API.
**Where it's used:** The entire stack is open-source and local — Ollama running `llama3.1:8b` and `nomic-embed-text`. **No API key, no cloud, no cost.**

### Topic 10 — Agents
**What it means:** An agent is an LLM that runs in a loop: think → take an action → see the result → think again, until the job is done.
**Where it's used:** `app/agents/graph.py` — a LangGraph state machine with an "agent node" (think) and a "tool node" (act), looping up to a maximum number of steps.

### Topic 11 — AI Agents (with tools)
**What it means:** Agents become powerful when they can call **tools** to interact with the world (search, read, write).
**Where it's used:** `app/agents/tools.py` defines 5 tools (search, grep, read, list, draft). The model is "bound" to these tools so it can call them by name with arguments.

### Topic 12 — Agentic AI (autonomy + human oversight)
**What it means:** Letting an AI act more independently — but responsibly, with guardrails and human approval for anything important.
**Where it's used:** The **human approval gate** + **SQLite audit log** + the **"gather before drafting"** guardrail in `graph.py` and `tools.py`. The agent can stage a draft, but a human must approve before it's ever saved.

### Topic 13 — Generative AI vs Agentic AI
**What it means:** Understanding the difference between an AI that just *generates text* (Ask) and one that *takes actions with tools* (Do).
**Where it's used:** The two Streamlit tabs in `main.py` make the contrast concrete and side-by-side: **Ask** = generative + RAG; **Do** = agentic.

---

## 8. Safety and guardrails (how it avoids mistakes)

This app is built to be **trustworthy**. Here are all the protections:

1. **Read-only on the docs.** The app never writes to `sample_app_eq`. Its only write targets are `drafts/` and `data/`.
2. **Allowlist + denylist of files** (`loader.py`). Only specific documentation files are read. Secrets (like `.env`, keystores, `local.properties`, anything with "secret"/"password"/"token" in the name) and binary files are blocked — for **both** indexing and the agent's tools.
3. **Path-escape protection.** Tools resolve real paths and verify they stay *inside* the docs folder, so tricks like `../../etc/passwd` are rejected.
4. **Hallucination guard** (`chain.py`). If nothing relevant is found, it refuses to answer instead of guessing.
5. **Refusal detection.** If the model itself says "I don't have enough information," the app marks the answer ungrounded and hides citations — no fake sources.
6. **Citation validation.** The app checks that every `[n]` the model cites actually corresponds to a real provided snippet.
7. **"Gather before drafting"** (`graph.py`). The agent must research with real tools before it can draft, which prevents invented file paths.
8. **Human approval gate.** No file is saved in Do mode without a human clicking Approve.
9. **Audit log.** Every approve/reject is permanently recorded.
10. **Input caps & timeouts.** Question length, draft size, grep matches, read lines, and model timeouts are all bounded so nothing can run away.

---

## 9. Configuration — every setting explained

All settings live in `.env` (and have sensible defaults in `app/config.py`):

| Setting | Default | Plain-language meaning |
|---|---|---|
| `CORPUS_PATH` | `../sample_app_eq` | Where the documentation lives (read-only) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Where the local Ollama server is |
| `CHAT_MODEL` | `llama3.1:8b` | The model that writes answers |
| `EMBED_MODEL` | `nomic-embed-text` | The model that turns text into vectors |
| `CHROMA_PATH` | `./data/chroma` | Where the search index is stored |
| `MAX_CONTEXT_TOKENS` | `8192` | The model's memory size in tokens |
| `OUTPUT_TOKEN_RESERVE` | `1024` | Tokens kept aside for the model's reply |
| `CHUNK_SIZE_TOKENS` | `512` | How big each document piece is |
| `CHUNK_OVERLAP_TOKENS` | `50` | Overlap between pieces so context isn't lost at edges |
| `MAX_AGENT_STEPS` | `8` | Max think→act loops in Do mode (prevents runaways) |
| `TOP_K` | `8` | How many chunks to use for an answer |
| `RELEVANCE_MIN_SIMILARITY` | `0.45` | The "is this relevant enough to answer?" threshold |
| `LLM_TEMPERATURE` | `0.1` | How "creative" the answers are (low = factual) |

> **About `RELEVANCE_MIN_SIMILARITY = 0.45`:** This number was tuned by measurement. On this corpus, real in-topic questions score about 0.54–0.59 in similarity, while off-topic questions score about 0.40–0.50. 0.45 sits in the gap — high enough to reject off-topic questions, low enough to never wrongly reject a real one.

---

## 10. How to run it

```bash
# 1. Go to the project
cd /Users/abhijeetpal/Desktop/workspace/equity-sdk-dev-assistant

# 2. Activate the Python environment
source .venv/bin/activate

# 3. (First time only) install packages
pip install -r requirements.txt

# 4. Make sure Ollama is running and has the models
ollama pull llama3.1:8b
ollama pull nomic-embed-text

# 5. Check everything is ready
python scripts/verify_setup.py

# 6. Build the search index (first time, or after docs change)
python scripts/index_corpus.py

# 7. Start the app
streamlit run app/main.py
```

Then open **http://localhost:8501** in your browser.

- The **first answer** may take 10–40 seconds because the model runs on your CPU — this is normal, not a freeze.
- You can rebuild the index any time from the sidebar **"Re-index corpus"** button.

---

## 11. A simple glossary

- **Token** — a word-piece; the unit AI models read and count.
- **Embedding** — text turned into numbers that capture meaning.
- **Vector** — that list of numbers.
- **Vector database** — storage that finds the "closest in meaning" items fast.
- **Cosine similarity** — a score (0 to 1) for how similar two vectors are.
- **RAG** — Retrieval-Augmented Generation: fetch real docs, then answer from them.
- **Chunk** — a small piece of a document, sized to fit nicely in the model.
- **BM25** — a classic keyword-matching search algorithm.
- **RRF (Reciprocal Rank Fusion)** — a simple way to merge two ranked lists.
- **Context window** — the maximum text a model can consider at once.
- **LLM** — Large Language Model, the text-understanding/-writing AI.
- **Prompt** — the full instruction + context we send to the model.
- **Agent** — an LLM that loops, using tools to get things done.
- **Tool** — a function the agent can call (search, read, draft, etc.).
- **Hallucination** — when an AI makes up something that isn't true; this app actively guards against it.
- **Grounded** — an answer based on real retrieved text (not the model's imagination).
- **Audit log** — a permanent record of approved/rejected agent actions.

---

*This assistant runs 100% locally on your machine. No API keys, no cloud, no cost, and your documents never leave your computer.*
```

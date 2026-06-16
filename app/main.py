"""Streamlit UI — Ask (Gen+RAG) and Do (Agentic) modes."""

import sys
from pathlib import Path

# Ensure project root on path when run via streamlit
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from app.agents.graph import approve_pending_draft, reject_pending_draft, run_agent
from app.agents.tools import get_pending_draft
from app.audit.log import init_audit_db, list_recent, log_action
from app.config import config
from app.ingestion.indexer import get_index_stats, index_corpus
from app.rag.chain import ask

st.set_page_config(
    page_title="Equity SDK Dev Assistant",
    page_icon="📚",
    layout="wide",
)

init_audit_db()


def _init_session():
    if "ask_history" not in st.session_state:
        st.session_state.ask_history = []
    if "last_ask_result" not in st.session_state:
        st.session_state.last_ask_result = None
    if "agent_result" not in st.session_state:
        st.session_state.agent_result = None
    if "pending_draft" not in st.session_state:
        st.session_state.pending_draft = None


def sidebar():
    st.sidebar.title("Equity SDK Assistant")
    st.sidebar.caption("Read-only corpus · Ollama local · No changes to sample_app_eq")

    stats = get_index_stats()
    st.sidebar.metric("Indexed chunks", stats.get("chunk_count", 0))
    if stats.get("indexed_at"):
        st.sidebar.caption(f"Last indexed: {stats['indexed_at'][:19]}")

    st.sidebar.markdown("**Models**")
    st.sidebar.text(f"Chat: {config.CHAT_MODEL}")
    st.sidebar.text(f"Embed: {config.EMBED_MODEL}")
    st.sidebar.text(f"Corpus: {config.CORPUS_PATH.name}")

    st.sidebar.markdown("**Context budget**")
    st.sidebar.text(f"Max tokens: {config.MAX_CONTEXT_TOKENS}")
    st.sidebar.text(f"Output reserve: {config.OUTPUT_TOKEN_RESERVE}")

    if st.sidebar.button("Re-index corpus", type="primary"):
        with st.spinner("Indexing (read-only)..."):
            result = index_corpus()
        st.sidebar.success(f"Indexed {result.get('chunks', 0)} chunks")
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.markdown("**13 topics demo**")
    st.sidebar.markdown(
        "Ask = Tokens, Embeddings, RAG, Vector DB, Context, LLM, Models, Gen AI  \n"
        "Do = LangChain, Open-source, Agents, AI Agents, Agentic AI"
    )


def tab_ask():
    st.subheader("Ask — Generative AI + RAG (read-only)")
    st.caption("No tools, no writes. Answers from indexed docs with citations.")

    for msg in st.session_state.ask_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask about Equity SDK architecture, setup, testing, agentic dev...")
    if question:
        st.session_state.ask_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving and generating..."):
                try:
                    result = ask(
                        question,
                        history=st.session_state.ask_history[:-1],
                    )
                    st.session_state.last_ask_result = result
                    st.markdown(result["answer"])
                except Exception as e:
                    st.error(f"Error: {e}")
                    st.info("Ensure Ollama is running and index exists. Run: python scripts/index_corpus.py")
                    return

        st.session_state.ask_history.append(
            {"role": "assistant", "content": result["answer"]}
        )

    if st.session_state.last_ask_result:
        result = st.session_state.last_ask_result
        with st.expander("Sources & token breakdown"):
            st.json(result.get("sources", []))
            st.json(result.get("token_breakdown", {}))
            st.caption(f"Router: {result.get('router', 'n/a')}")


def tab_do():
    st.subheader("Do — Agentic AI (tools + human approval)")
    st.caption("Agent uses tools on read-only corpus. Drafts require your approval.")

    goal = st.text_area(
        "Goal",
        placeholder="e.g. Draft an onboarding reading list for new Android devs on equity_sdk",
        height=80,
    )
    if st.button("Run agent", type="primary") and goal.strip():
        with st.spinner("Agent working..."):
            try:
                st.session_state.agent_result = run_agent(goal.strip())
                pending = get_pending_draft()
                st.session_state.pending_draft = pending if pending else None
            except Exception as e:
                st.error(f"Agent error: {e}")
                st.info("Ensure Ollama is running with llama3.1:8b")

    result = st.session_state.agent_result
    if result:
        st.markdown(f"**Status:** `{result.get('status')}` · **Steps:** {result.get('steps', 0)}")

        if result.get("final_answer"):
            st.markdown("**Agent response:**")
            st.markdown(result["final_answer"])

        trace = result.get("trace", [])
        if trace:
            with st.expander("Agent trace (tools & reasoning)", expanded=True):
                for i, step in enumerate(trace, 1):
                    st.markdown(f"**Step {i}** — `{step.get('type')}`")
                    if step.get("tool_calls"):
                        st.json(step["tool_calls"])
                    if step.get("name"):
                        st.caption(f"Tool: {step['name']}")
                    if step.get("content"):
                        st.text(step["content"][:1000])

    pending = st.session_state.pending_draft or get_pending_draft()
    if pending:
        st.warning("Draft pending approval")
        st.markdown(f"**Title:** {pending.get('title')}")
        st.markdown(pending.get("body", "")[:4000])
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Approve draft", type="primary"):
                path = approve_pending_draft(st.session_state.agent_result.get("goal", "") if result else "")
                if path:
                    log_action(
                        action="draft_markdown",
                        status="approved",
                        title=pending.get("title"),
                        goal=goal if goal else None,
                        draft_path=path,
                    )
                    st.success(f"Saved to {path}")
                    st.session_state.pending_draft = None
                    st.session_state.agent_result = None
                    st.rerun()
        with col2:
            if st.button("Reject draft"):
                reject_pending_draft()
                log_action(
                    action="draft_markdown",
                    status="rejected",
                    title=pending.get("title"),
                    goal=goal if goal else None,
                )
                st.session_state.pending_draft = None
                st.info("Draft rejected.")
                st.rerun()

    st.markdown("---")
    st.markdown("**Audit log (approved/rejected actions)**")
    entries = list_recent(10)
    if entries:
        st.dataframe(entries, use_container_width=True)
    else:
        st.caption("No audit entries yet.")


def main():
    _init_session()
    sidebar()

    st.title("Equity SDK Developer Assistant")
    st.markdown(
        "Practical demo of **all 13 AI topics** on the real `sample_app_eq` documentation corpus. "
        "**Ask** = generative + RAG. **Do** = agentic workflow with tools and approval gates."
    )

    tab1, tab2 = st.tabs(["Ask (Generative + RAG)", "Do (Agentic AI)"])
    with tab1:
        tab_ask()
    with tab2:
        tab_do()


if __name__ == "__main__":
    main()

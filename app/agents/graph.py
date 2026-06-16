"""LangGraph agent for Do mode."""

from pathlib import Path
from typing import List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, StateGraph

from app.agents.state import AgentState
from app.agents.tools import ALL_TOOLS, TOOL_MAP, clear_pending_draft, get_pending_draft
from app.config import config
from app.models.ollama_client import get_chat_model, with_resilience
from app.rag.prompt import AGENT_SYSTEM

# Tools that gather grounding information. draft_markdown is gated until at least
# one of these has run, so the agent cannot draft from imagination (which is how
# invented file paths leaked into deliverables).
_INFO_TOOLS = {"search_knowledge_base", "grep_corpus", "read_file", "list_directory"}


def _build_graph():
    # Tool outputs accumulate in the message history, so give the agent the full
    # context window. Retry wraps the bound model for transient Ollama errors.
    llm = with_resilience(
        get_chat_model(
            temperature=config.AGENT_TEMPERATURE,
            num_ctx=config.MAX_CONTEXT_TOKENS,
        ).bind_tools(ALL_TOOLS)
    )

    def tool_node(state: AgentState) -> dict:
        """Execute tool calls, but refuse draft_markdown until the agent has
        gathered context with an info tool first."""
        last = state["messages"][-1]
        info_used = state.get("info_tools_used", 0)
        out_messages = []
        new_info = 0
        for call in getattr(last, "tool_calls", []) or []:
            name = call.get("name", "")
            args = call.get("args", {}) or {}
            call_id = call.get("id", "")
            if name == "draft_markdown" and info_used + new_info == 0:
                content = (
                    "BLOCKED: You must gather context before drafting. Call "
                    "search_knowledge_base (and read_file/grep_corpus if needed) to verify the "
                    "relevant docs and file paths, THEN call draft_markdown. Do not invent paths."
                )
                out_messages.append(ToolMessage(content=content, name=name, tool_call_id=call_id))
                continue
            tool = TOOL_MAP.get(name)
            if tool is None:
                out_messages.append(
                    ToolMessage(content=f"Unknown tool: {name}", name=name, tool_call_id=call_id)
                )
                continue
            try:
                result = tool.invoke(args)
            except Exception as e:  # surface as observation, keep the loop alive
                result = f"Tool error: {e}"
            if name in _INFO_TOOLS:
                new_info += 1
            out_messages.append(ToolMessage(content=str(result), name=name, tool_call_id=call_id))
        return {"messages": out_messages, "info_tools_used": info_used + new_info}

    def agent_node(state: AgentState) -> dict:
        messages = state["messages"]
        response = llm.invoke(messages)
        return {"messages": [response], "steps": state.get("steps", 0) + 1}

    def should_continue(state: AgentState) -> str:
        if state.get("steps", 0) >= config.MAX_AGENT_STEPS:
            return "end"
        messages = state["messages"]
        if not messages:
            return "end"
        last = messages[-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            # Check if draft tool called — stop for approval after tools run
            return "tools"
        return "end"

    def after_tools(state: AgentState) -> dict:
        pending = get_pending_draft()
        if pending:
            return {
                "status": "awaiting_approval",
                "pending_approval": True,
            }
        return {"status": "running", "pending_approval": False}

    def route_after_tools(state: AgentState) -> str:
        if state.get("pending_approval"):
            return "end"
        if state.get("steps", 0) >= config.MAX_AGENT_STEPS:
            return "end"
        return "agent"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("post_tools", after_tools)

    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
    graph.add_edge("tools", "post_tools")
    graph.add_conditional_edges("post_tools", route_after_tools, {"agent": "agent", "end": END})

    return graph.compile()


_graph = None


def get_agent_graph():
    global _graph
    if _graph is None:
        _graph = _build_graph()
    return _graph


def run_agent(goal: str) -> dict:
    """Execute agent until complete, awaiting approval, or max steps."""
    clear_pending_draft()
    graph = get_agent_graph()
    initial: AgentState = {
        "messages": [
            SystemMessage(content=AGENT_SYSTEM),
            HumanMessage(content=f"Goal: {goal}"),
        ],
        "goal": goal,
        "steps": 0,
        "status": "running",
        "pending_approval": False,
        "final_answer": None,
        "info_tools_used": 0,
    }
    result = graph.invoke(initial)
    trace = _extract_trace(result.get("messages", []))
    pending = get_pending_draft()
    final = _last_ai_text(result.get("messages", []))

    # Derive a clean terminal status for display. The in-graph "running" status
    # is an intermediate value; by the time invoke() returns the run is over.
    if pending:
        status = "awaiting_approval"
    elif result.get("steps", 0) >= config.MAX_AGENT_STEPS:
        status = "max_steps_reached"
    else:
        status = "complete"

    return {
        "status": status,
        "pending_draft": pending,
        "trace": trace,
        "final_answer": final,
        "steps": result.get("steps", 0),
        "goal": goal,
    }


def _extract_trace(messages: list) -> List[dict]:
    trace = []
    for m in messages:
        if isinstance(m, AIMessage):
            entry = {"type": "ai", "content": (m.content or "")[:500]}
            if m.tool_calls:
                entry["tool_calls"] = [
                    {"name": tc.get("name"), "args": tc.get("args")}
                    for tc in m.tool_calls
                ]
            trace.append(entry)
        elif isinstance(m, ToolMessage):
            trace.append(
                {
                    "type": "tool",
                    "name": m.name,
                    "content": (m.content or "")[:800],
                }
            )
        elif isinstance(m, HumanMessage):
            trace.append({"type": "human", "content": (m.content or "")[:300]})
    return trace


def _last_ai_text(messages: list) -> Optional[str]:
    for m in reversed(messages):
        if isinstance(m, AIMessage) and m.content and not m.tool_calls:
            return str(m.content)
    return None


def approve_pending_draft(goal: str) -> Optional[str]:
    """Write staged draft to disk after human approval."""
    pending = get_pending_draft()
    if not pending:
        return None
    path = Path(pending["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    content = f"# {pending['title']}\n\n{pending['body']}\n"
    path.write_text(content, encoding="utf-8")
    clear_pending_draft()
    return str(path)


def reject_pending_draft() -> None:
    clear_pending_draft()

"""Agent state schema."""

from typing import Annotated, List, Optional, TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    goal: str
    steps: int
    status: str
    pending_approval: bool
    final_answer: Optional[str]
    # Count of information-gathering tool calls (search/grep/read/list) executed
    # so far. Used to block draft_markdown until the agent has grounded itself.
    info_tools_used: int

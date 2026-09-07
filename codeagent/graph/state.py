"""
Typed state object for the CodeAgent LangGraph.

Carries query, routing decision, retrieved context, tool results, and final answer
through the router → execute → respond pipeline.
"""

from __future__ import annotations

from typing import Any, Literal, TypedDict


RouteType = Literal["retrieve", "tool_call", "direct", "blocked"]


class AgentState(TypedDict, total=False):
    """State passed between LangGraph nodes."""

    query: str
    route: RouteType
    retrieved_chunks: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    tool_result: dict[str, Any] | None
    final_answer: str
    latency_ms: float

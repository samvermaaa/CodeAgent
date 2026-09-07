"""
LangGraph assembly for CodeAgent.

Wires guardrail → router → execute → respond into a StateGraph with stdout logging on transitions.
"""

from __future__ import annotations

import logging
import time
from functools import partial
from typing import Any

from langgraph.graph import END, StateGraph

from codeagent.config import Settings, get_settings
from codeagent.graph.execute import execute_node
from codeagent.graph.guardrail_node import guardrail_node
from codeagent.graph.respond import respond_node
from codeagent.graph.router import router_node
from codeagent.graph.state import AgentState
from codeagent.llm import create_llm_client
from codeagent.llm.base import LLMClient
from codeagent.rag.vectorstore import VectorStore

logger = logging.getLogger(__name__)


def _log_transition(node_name: str, state: AgentState) -> None:
    """Log state transition for debuggability."""
    print(
        f"[graph] -> {node_name} | route={state.get('route')} | "
        f"chunks={len(state.get('retrieved_chunks') or [])} | "
        f"tool_calls={len(state.get('tool_calls') or [])}",
        flush=True,
    )


def build_graph(
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    vectorstore: VectorStore | None = None,
) -> Any:
    """Build and compile the CodeAgent LangGraph."""
    settings = settings or get_settings()
    llm = llm or create_llm_client(settings)
    vectorstore = vectorstore or VectorStore(settings)
    vectorstore.ensure_index()

    graph = StateGraph(AgentState)

    def _guardrail(state: AgentState) -> dict[str, Any]:
        _log_transition("guardrail", state)
        return guardrail_node(state)

    def _router(state: AgentState) -> dict[str, Any]:
        _log_transition("router", state)
        return router_node(state, llm)

    def _execute(state: AgentState) -> dict[str, Any]:
        _log_transition("execute", state)
        return execute_node(state, llm, vectorstore, settings.repo_path)

    def _respond(state: AgentState) -> dict[str, Any]:
        _log_transition("respond", state)
        return respond_node(state, llm)

    def _route_after_guardrail(state: AgentState) -> str:
        if state.get("route") == "blocked":
            return "respond"
        return "router"

    graph.add_node("guardrail", _guardrail)
    graph.add_node("router", _router)
    graph.add_node("execute", _execute)
    graph.add_node("respond", _respond)

    graph.set_entry_point("guardrail")
    graph.add_conditional_edges(
        "guardrail",
        _route_after_guardrail,
        {"respond": "respond", "router": "router"},
    )
    graph.add_edge("router", "execute")
    graph.add_edge("execute", "respond")
    graph.add_edge("respond", END)

    return graph.compile()


def run_query(
    question: str,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    vectorstore: VectorStore | None = None,
) -> dict[str, Any]:
    """Run a single query through the graph and return structured output."""
    settings = settings or get_settings()
    app = build_graph(settings, llm, vectorstore)

    start = time.perf_counter()
    result = app.invoke({"query": question})
    latency_ms = (time.perf_counter() - start) * 1000

    return {
        "answer": result.get("final_answer", ""),
        "route_taken": result.get("route", "retrieve"),
        "tool_calls": result.get("tool_calls") or [],
        "latency_ms": round(latency_ms, 2),
    }

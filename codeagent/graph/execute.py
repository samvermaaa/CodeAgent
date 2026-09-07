"""
Execute node for the CodeAgent LangGraph.

Branches on route: retrieve runs vector search; tool_call invokes read-only tools
via native function calling with guardrail enforcement.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from codeagent.graph.state import AgentState
from codeagent.llm.base import LLMClient
from codeagent.rag.vectorstore import VectorStore
from codeagent.tools import ALL_TOOL_SCHEMAS, execute_tool

logger = logging.getLogger(__name__)

EXECUTE_SYSTEM = """You are a tool-calling assistant for the FounderOS codebase.
When the user needs a concrete action, call exactly one of the available tools.
For file reads, use repo-relative paths like app/auth/service.py.
Only use read-only tools. Never attempt write, delete, or shell execution."""


def _retrieve_context(query: str, vectorstore: VectorStore, top_k: int = 5) -> list[dict[str, Any]]:
    """Run similarity search and format chunks for the respond node."""
    results = vectorstore.search_with_scores(query, k=top_k)
    logger.info("[execute:retrieve] found %d chunks", len(results))
    return results


def execute_node(
    state: AgentState,
    llm: LLMClient,
    vectorstore: VectorStore,
    repo_root: Any,
) -> dict[str, Any]:
    """Branch on route and gather context or tool output."""
    route = state.get("route", "retrieve")
    query = state["query"]
    logger.info("[execute] route=%s", route)

    if route == "direct":
        logger.info("[execute:direct] skipping retrieval/tools")
        return {"retrieved_chunks": [], "tool_result": None, "tool_calls": []}

    if route == "retrieve":
        chunks = _retrieve_context(query, vectorstore)
        return {"retrieved_chunks": chunks, "tool_result": None, "tool_calls": []}

    # tool_call route (destructive-intent already checked at graph entry)
    response = llm.chat(
        messages=[
            {"role": "system", "content": EXECUTE_SYSTEM},
            {"role": "user", "content": query},
        ],
        tools=ALL_TOOL_SCHEMAS,
    )

    tool_calls_log: list[dict[str, Any]] = []
    tool_result: dict[str, Any] | None = None

    if response.tool_calls:
        tc = response.tool_calls[0]
        logger.info("[execute:tool_call] tool=%s args=%s", tc.name, tc.arguments)
        tool_calls_log.append({"name": tc.name, "arguments": tc.arguments})
        tool_result = execute_tool(
            tc.name,
            tc.arguments,
            repo_root=repo_root,
            vectorstore=vectorstore,
        )
        if tool_result.get("status") == "refused":
            logger.warning("[execute:tool_call] guardrail refused: %s", tool_result.get("reason"))
    else:
        # Fallback: treat as retrieval if LLM didn't call a tool
        chunks = _retrieve_context(query, vectorstore)
        return {"retrieved_chunks": chunks, "tool_result": None, "tool_calls": []}

    return {
        "retrieved_chunks": [],
        "tool_result": tool_result,
        "tool_calls": tool_calls_log,
    }

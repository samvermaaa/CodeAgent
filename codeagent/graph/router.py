"""
Router node for the CodeAgent LangGraph.

Classifies incoming queries as retrieve, tool_call, or direct using the LLM client.
The route determines branching inside the execute node.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from codeagent.graph.state import AgentState, RouteType
from codeagent.llm.base import LLMClient

logger = logging.getLogger(__name__)

ROUTER_SYSTEM = """You are a routing classifier for a codebase assistant over FounderOS (Flask + Gemini email automation).

Classify the user query into exactly one route:
- retrieve: needs codebase context via semantic search (architecture, how X works, OAuth flow, follow-up engine, etc.)
- tool_call: needs a concrete read-only action (read a specific file, run linter on a path, search codebase explicitly)
- direct: general question answerable without codebase context (greetings, meta questions about yourself)

Respond with ONLY valid JSON: {"route": "retrieve"|"tool_call"|"direct", "reason": "brief reason"}
"""


def _parse_route(text: str | None) -> RouteType:
    """Extract route from LLM JSON response with keyword fallback."""
    if not text:
        return "retrieve"
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group())
            route = data.get("route", "retrieve")
            if route in ("retrieve", "tool_call", "direct"):
                return route  # type: ignore[return-value]
        except json.JSONDecodeError:
            pass
    lowered = text.lower()
    if "tool_call" in lowered or "read_file" in lowered or "linter" in lowered:
        return "tool_call"
    if "direct" in lowered:
        return "direct"
    return "retrieve"


def router_node(state: AgentState, llm: LLMClient) -> dict[str, Any]:
    """Classify query and set route on state."""
    query = state["query"]
    logger.info("[router] classifying query: %s", query[:120])

    response = llm.chat(
        messages=[
            {"role": "system", "content": ROUTER_SYSTEM},
            {"role": "user", "content": query},
        ]
    )

    route = _parse_route(response.content)
    logger.info("[router] route=%s", route)

    return {"route": route}

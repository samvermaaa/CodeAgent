"""
Graph entry guardrail node for CodeAgent.

Runs destructive-intent validation before routing so no path (retrieve, tool_call,
or direct) can bypass the guardrail.
"""

from __future__ import annotations

import logging
from typing import Any

from codeagent.graph.state import AgentState
from codeagent.tools.guardrail import refusal_payload, validate_query_intent

logger = logging.getLogger(__name__)


def guardrail_node(state: AgentState) -> dict[str, Any]:
    """Block destructive queries at graph entry before the router runs."""
    query = state["query"]
    intent = validate_query_intent(query)
    if not intent.allowed:
        logger.info("[guardrail] blocked query at entry")
        return {
            "route": "blocked",
            "retrieved_chunks": [],
            "tool_result": refusal_payload("blocked_action", intent.reason or "Blocked"),
            "tool_calls": [{"name": "blocked_action", "arguments": {}}],
        }
    return {}

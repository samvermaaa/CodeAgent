"""
Respond node for the CodeAgent LangGraph.

Synthesizes the final answer from retrieved chunks and/or tool output using the LLM client.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from codeagent.graph.state import AgentState
from codeagent.llm.base import LLMClient

logger = logging.getLogger(__name__)

RESPOND_SYSTEM = """You are CodeAgent, an expert assistant for the FounderOS codebase
(a Flask + Gemini outbound email automation platform).

Answer the user's question using ONLY the provided context and tool results.
When citing code, include file paths (e.g. app/auth/service.py).
If context is insufficient, say so clearly.
If a tool was refused by the guardrail, explain that the action is not permitted.
Be concise, accurate, and interview-ready in tone."""


def _format_context(chunks: list[dict[str, Any]]) -> str:
    if not chunks:
        return "No retrieved context."
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(
            f"--- Chunk {i}: {chunk.get('file_path')} (lines {chunk.get('start_line')}-{chunk.get('end_line')}) ---\n"
            f"{chunk.get('content', '')}"
        )
    return "\n\n".join(parts)


def respond_node(state: AgentState, llm: LLMClient) -> dict[str, Any]:
    """Generate final answer from gathered context."""
    query = state["query"]
    route = state.get("route", "retrieve")
    chunks = state.get("retrieved_chunks") or []
    tool_result = state.get("tool_result")
    tool_calls = state.get("tool_calls") or []

    logger.info("[respond] synthesizing answer for route=%s", route)

    if route == "blocked" and tool_result:
        answer = tool_result.get("message", "This action was blocked by the CodeAgent guardrail.")
        reason = tool_result.get("reason")
        if reason:
            answer = f"{answer} {reason}"
        logger.info("[respond] returning guardrail refusal without LLM call")
        return {"final_answer": answer}

    context_block = _format_context(chunks)
    tool_block = json.dumps(tool_result, indent=2) if tool_result else "None"

    user_prompt = f"""User question: {query}

Route taken: {route}

Retrieved context:
{context_block}

Tool calls: {json.dumps(tool_calls, indent=2)}

Tool result:
{tool_block}

Provide a grounded answer citing file paths where relevant."""

    response = llm.chat(
        messages=[
            {"role": "system", "content": RESPOND_SYSTEM},
            {"role": "user", "content": user_prompt},
        ]
    )

    answer = response.content or "I could not generate an answer."
    logger.info("[respond] answer length=%d", len(answer))

    return {"final_answer": answer}

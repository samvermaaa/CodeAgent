"""
search_codebase tool — semantic search over the FounderOS vector store.

Returns top-3 chunks with file paths. Defined with JSON schema for native LLM function calling.
"""

from __future__ import annotations

from typing import Any

from codeagent.rag.vectorstore import VectorStore

TOOL_NAME = "search_codebase"

TOOL_SCHEMA: dict[str, Any] = {
    "name": TOOL_NAME,
    "description": (
        "Semantic search over the FounderOS codebase. "
        "Use when you need to find relevant code or documentation by meaning."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Natural language search query over the codebase.",
            }
        },
        "required": ["query"],
    },
}


def search_codebase(query: str, vectorstore: VectorStore) -> dict[str, Any]:
    """Execute semantic search and return top 3 chunks."""
    results = vectorstore.search_with_scores(query, k=3)
    return {"status": "ok", "query": query, "results": results}

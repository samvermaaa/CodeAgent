"""
Tool registry and dispatcher for CodeAgent.

Exposes JSON schemas for LLM function calling and routes validated tool invocations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from codeagent.rag.vectorstore import VectorStore
from codeagent.tools.guardrail import refusal_payload, validate_tool_call
from codeagent.tools.read_file import TOOL_SCHEMA as READ_FILE_SCHEMA
from codeagent.tools.read_file import read_file
from codeagent.tools.run_linter import TOOL_SCHEMA as RUN_LINTER_SCHEMA
from codeagent.tools.run_linter import run_linter
from codeagent.tools.search_codebase import TOOL_SCHEMA as SEARCH_SCHEMA
from codeagent.tools.search_codebase import search_codebase

ALL_TOOL_SCHEMAS = [SEARCH_SCHEMA, READ_FILE_SCHEMA, RUN_LINTER_SCHEMA]


def execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    repo_root: Path,
    vectorstore: VectorStore,
) -> dict[str, Any]:
    """Validate guardrail then dispatch to the appropriate read-only tool."""
    check = validate_tool_call(tool_name, arguments, repo_root)
    if not check.allowed:
        return refusal_payload(tool_name, check.reason or "Blocked by guardrail")

    if tool_name == "search_codebase":
        return search_codebase(arguments.get("query", ""), vectorstore)
    if tool_name == "read_file":
        return read_file(arguments.get("path", ""), repo_root)
    if tool_name == "run_linter":
        return run_linter(arguments.get("path", ""), repo_root)

    return refusal_payload(tool_name, f"Unknown tool: {tool_name}")

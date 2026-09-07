"""
Hard guardrail for CodeAgent tool execution.

Enforces a denylist of tool names and validates all file paths stay within the
repo root before any read-only tool runs. Violations are logged and rejected in code.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ALLOWED_TOOLS = frozenset({"search_codebase", "read_file", "run_linter"})

DESTRUCTIVE_PATTERN = re.compile(
    r"\b(delete|remove|write|overwrite|drop|truncate|execute|run\s+shell|rm\s+-)\b",
    re.IGNORECASE,
)


@dataclass
class GuardrailResult:
    """Outcome of a guardrail check."""

    allowed: bool
    reason: str | None = None


def validate_query_intent(query: str) -> GuardrailResult:
    """Block queries that request write, delete, or execution actions."""
    if DESTRUCTIVE_PATTERN.search(query):
        reason = "Query requests a destructive or non-read-only action"
        logger.warning("GUARDRAIL VIOLATION: %s — query=%r", reason, query[:120])
        return GuardrailResult(allowed=False, reason=reason)
    return GuardrailResult(allowed=True)


def validate_tool_call(tool_name: str, arguments: dict[str, Any], repo_root: Path) -> GuardrailResult:
    """
    Reject disallowed tool names or paths outside the repo root.

    This is enforced in code, not via prompt instructions.
    """
    if tool_name not in ALLOWED_TOOLS:
        reason = f"Tool '{tool_name}' is not in the allowlist {sorted(ALLOWED_TOOLS)}"
        logger.warning("GUARDRAIL VIOLATION: %s", reason)
        return GuardrailResult(allowed=False, reason=reason)

    path_arg = arguments.get("path")
    if path_arg is not None:
        result = validate_repo_path(str(path_arg), repo_root)
        if not result.allowed:
            logger.warning("GUARDRAIL VIOLATION: %s", result.reason)
        return result

    return GuardrailResult(allowed=True)


def validate_repo_path(path_str: str, repo_root: Path) -> GuardrailResult:
    """Ensure resolved path stays within repo_root (no path traversal)."""
    repo_root = repo_root.resolve()
    try:
        candidate = (repo_root / path_str).resolve()
    except (OSError, ValueError) as exc:
        reason = f"Invalid path: {path_str} ({exc})"
        return GuardrailResult(allowed=False, reason=reason)

    if not str(candidate).startswith(str(repo_root)):
        reason = f"Path traversal blocked: '{path_str}' resolves outside repo root"
        return GuardrailResult(allowed=False, reason=reason)

    return GuardrailResult(allowed=True)


def refusal_payload(tool_name: str, reason: str) -> dict[str, Any]:
    """Structured refusal returned when guardrail blocks a tool call."""
    return {
        "status": "refused",
        "tool": tool_name,
        "reason": reason,
        "message": "This action was blocked by the CodeAgent guardrail. Only read-only operations within the repo are permitted.",
    }

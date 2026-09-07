"""
read_file tool — reads a specific file from the local FounderOS clone.

Path must stay within the repo directory. Guardrail validates before execution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

TOOL_NAME = "read_file"

TOOL_SCHEMA: dict[str, Any] = {
    "name": TOOL_NAME,
    "description": (
        "Read the raw contents of a specific file in the FounderOS repository. "
        "Provide a repo-relative path such as 'app/auth/service.py'."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Repo-relative file path to read.",
            }
        },
        "required": ["path"],
    },
}


def read_file(path: str, repo_root: Path) -> dict[str, Any]:
    """Read file content after path validation."""
    full_path = (repo_root / path).resolve()
    if not full_path.exists():
        return {"status": "error", "path": path, "message": "File not found"}
    if not full_path.is_file():
        return {"status": "error", "path": path, "message": "Path is not a file"}
    content = full_path.read_text(encoding="utf-8", errors="replace")
    return {"status": "ok", "path": path, "content": content, "size_bytes": len(content.encode())}

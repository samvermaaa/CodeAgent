"""
run_linter tool — runs ruff against a file or directory within the repo.

Returns structured JSON findings. Read-only; no file modifications.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

TOOL_NAME = "run_linter"

TOOL_SCHEMA: dict[str, Any] = {
    "name": TOOL_NAME,
    "description": (
        "Run the ruff linter on a file or directory within the FounderOS repo. "
        "Returns structured lint findings as JSON."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Repo-relative file or directory path to lint.",
            }
        },
        "required": ["path"],
    },
}


def run_linter(path: str, repo_root: Path) -> dict[str, Any]:
    """Run ruff and return parsed JSON output."""
    target = (repo_root / path).resolve()
    if not target.exists():
        return {"status": "error", "path": path, "message": "Path not found"}

    cmd = ["ruff", "check", str(target), "--output-format", "json"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        return {
            "status": "error",
            "path": path,
            "message": "ruff is not installed. Install with: pip install ruff",
        }
    except subprocess.TimeoutExpired:
        return {"status": "error", "path": path, "message": "Linter timed out"}

    findings: list[dict[str, Any]] = []
    if proc.stdout.strip():
        try:
            findings = json.loads(proc.stdout)
        except json.JSONDecodeError:
            findings = [{"raw_output": proc.stdout}]

    return {
        "status": "ok",
        "path": path,
        "exit_code": proc.returncode,
        "finding_count": len(findings) if isinstance(findings, list) else 0,
        "findings": findings,
        "stderr": proc.stderr.strip() or None,
    }

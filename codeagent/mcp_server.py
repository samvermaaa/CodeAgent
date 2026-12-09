"""
MCP server: exposes CodeAgent's index and tools to any MCP client (Claude Code, Cursor, ...).

    claude mcp add codeagent -- codeagent mcp --repo /path/to/repo

The client's own model does the reasoning; CodeAgent provides hybrid search, symbol lookup,
safe file reads and the health report over any repo.
"""

from __future__ import annotations

import json

from codeagent.config import get_settings
from codeagent.index import get_index
from codeagent.tools import Toolbox


def build_server(default_repo: str | None = None):
    from mcp.server import MCPServer

    server = MCPServer("codeagent", instructions=(
        "Code search and analysis over a git repository. Pass `repo` as a local path, git URL or GitHub "
        "owner/repo; it is indexed on first use." + (f" Default repo: {default_repo}." if default_repo else "")))

    def _tools(repo: str | None) -> Toolbox:
        target = repo or default_repo
        if not target:
            raise ValueError("Pass `repo` (no default repo configured)")
        s = get_settings()
        return Toolbox(get_index(target, s), top_k=s.top_k)

    def _run(repo: str | None, name: str, args: dict) -> str:
        return json.dumps(_tools(repo).call(name, args), ensure_ascii=False)

    @server.tool(description="Hybrid semantic + keyword search; returns chunks with path:start-end.")
    def search_code(query: str, repo: str | None = None, k: int = 8, path_prefix: str | None = None) -> str:
        return _run(repo, "search_code", {"query": query, "k": k, "path_prefix": path_prefix})

    @server.tool(description="Find where a function/class/method/type is defined.")
    def find_symbol(name: str, repo: str | None = None) -> str:
        return _run(repo, "find_symbol", {"name": name})

    @server.tool(description="Find usages of an identifier (definitions excluded).")
    def find_references(name: str, repo: str | None = None) -> str:
        return _run(repo, "find_references", {"name": name})

    @server.tool(description="Regex search across indexed files.")
    def grep(pattern: str, repo: str | None = None, path_glob: str | None = None) -> str:
        return _run(repo, "grep", {"pattern": pattern, "path_glob": path_glob})

    @server.tool(description="Read numbered lines of an indexed file (max 250 per call).")
    def read_file(path: str, repo: str | None = None, start_line: int = 1, end_line: int | None = None) -> str:
        return _run(repo, "read_file", {"path": path, "start_line": start_line, "end_line": end_line})

    @server.tool(description="Languages, frameworks, packages, entry points and layout of the repo.")
    def repo_overview(repo: str | None = None) -> str:
        return _run(repo, "repo_overview", {})

    @server.tool(description="Static health report (complexity, hotspots, risky patterns, secrets) as Markdown.")
    def assess_repo(repo: str | None = None) -> str:
        from codeagent.assess import assess, to_markdown

        return to_markdown(assess(_tools(repo).index))

    return server

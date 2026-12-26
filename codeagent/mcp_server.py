"""
MCP server: exposes CodeAgent's index and tools to any MCP client (Claude Code, Cursor, ...).

    claude mcp add codeagent -- codeagent mcp --repo /path/to/repo

The client's own model does the reasoning; CodeAgent provides hybrid search, symbol lookup,
safe file reads and the health report over any repo.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import wraps

from codeagent.config import get_settings
from codeagent.index import RepoIndex, get_index, is_stale
from codeagent.llm.base import LLMError
from codeagent.tools import Toolbox

MAX_PACKS = 12  # claims returned per call when the client's model has to judge


def build_server(default_repo: str | None = None):
    from mcp.server import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError

    server = MCPServer("codeagent", instructions=(
        "Code search and analysis over a git repository. Pass `repo` as a local path, git URL or GitHub "
        "owner/repo; it is indexed on first use." + (f" Default repo: {default_repo}." if default_repo else "")))

    loaded: dict[str, RepoIndex] = {}

    def _index(repo: str | None) -> RepoIndex:
        target = repo or default_repo
        if not target:
            raise ValueError("Pass `repo` (no default repo configured)")
        s = get_settings()
        if target not in loaded or is_stale(loaded[target], s):
            loaded[target] = get_index(target, s)
        return loaded[target]

    def tool(description: str) -> Callable:
        """A tool whose errors reach the client as text instead of "Error executing tool"."""
        def add(fn: Callable) -> Callable:
            @wraps(fn)
            def run(*args, **kwargs):
                try:
                    return fn(*args, **kwargs)
                except (ValueError, OSError, LLMError) as exc:  # SourceError is a ValueError
                    raise ToolError(str(exc)) from exc
            return server.tool(description=description)(run)
        return add

    def _tools(repo: str | None) -> Toolbox:
        return Toolbox(_index(repo), top_k=get_settings().top_k)

    def _run(repo: str | None, name: str, args: dict) -> str:
        return json.dumps(_tools(repo).call(name, args), ensure_ascii=False)

    @tool(description="Hybrid semantic + keyword search; returns chunks with path:start-end.")
    def search_code(query: str, repo: str | None = None, k: int = 8, path_prefix: str | None = None) -> str:
        return _run(repo, "search_code", {"query": query, "k": k, "path_prefix": path_prefix})

    @tool(description="Find where a function/class/method/type is defined.")
    def find_symbol(name: str, repo: str | None = None) -> str:
        return _run(repo, "find_symbol", {"name": name})

    @tool(description="Find usages of an identifier (definitions excluded).")
    def find_references(name: str, repo: str | None = None) -> str:
        return _run(repo, "find_references", {"name": name})

    @tool(description="Regex search across indexed files.")
    def grep(pattern: str, repo: str | None = None, path_glob: str | None = None) -> str:
        return _run(repo, "grep", {"pattern": pattern, "path_glob": path_glob})

    @tool(description="Read numbered lines of an indexed file (max 250 per call).")
    def read_file(path: str, repo: str | None = None, start_line: int = 1, end_line: int | None = None) -> str:
        return _run(repo, "read_file", {"path": path, "start_line": start_line, "end_line": end_line})

    @tool(description="Check statements about the repo against its code before you show them to the user: your own "
                             "answer, a README, a PR description. Returns supported / contradicted / miscited / unproven "
                             "per statement with the deciding code. Cite code as path:start-end in the text.")
    def verify_answer(text: str, repo: str | None = None) -> str:
        if len(text) > 20_000:
            raise ToolError(f"The text has {len(text):,} characters and the limit is 20,000: send it in parts")
        return _verify(text, _index(repo))

    @tool(description="Languages, frameworks, packages, entry points and layout of the repo.")
    def repo_overview(repo: str | None = None) -> str:
        return _run(repo, "repo_overview", {})

    @tool(description="Static health report (complexity, hotspots, risky patterns, secrets) as Markdown.")
    def assess_repo(repo: str | None = None) -> str:
        from codeagent.assess import assess, to_markdown

        return to_markdown(assess(_tools(repo).index))

    return server


def _verify(text: str, index: RepoIndex) -> str:
    from codeagent import verify as V
    from codeagent.llm import create_llm

    try:
        llm = create_llm(get_settings())
    except (ValueError, ImportError):  # no key: hand the evidence and the rules to the client's own model
        claims = V.checkable(text, index)
        packs = "\n\n".join(V.Pack(c, index).render() for c in claims[:MAX_PACKS])
        more = f"\n\n{len(claims) - MAX_PACKS} more statements were left out; send them separately." if len(claims) > MAX_PACKS else ""
        return (f"No model key is configured, so judge each statement yourself from this evidence.\n\n{V.RULES}\n\n"
                f"{packs}{more}") if claims else "No checkable statements found."
    return V.to_markdown(V.verify_text(text, index, llm))

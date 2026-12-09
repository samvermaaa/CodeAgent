"""
Read-only tools the agent can call. There is no write or exec tool, so the agent is read-only by
construction; the checks here cover what it can *read*: only indexed files (never ignored or
secret files), only inside the repo root, with size caps so one call can't flood the context.

The Toolbox also records every line range it has shown the model ("evidence"), which is how
answer citations are verified afterwards.
"""

from __future__ import annotations

import fnmatch
import inspect
import re
from collections import defaultdict
from typing import Any

from codeagent.chunking import split_lines
from codeagent.index import RepoIndex
from codeagent.profile import build_profile
from codeagent.safety import is_ignored, resolve_inside

MAX_READ_LINES = 250
MAX_GREP_RESULTS = 60
MAX_PATTERN = 300

SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "search_code",
        "description": "Hybrid semantic + keyword search over the repository. Returns the best-matching "
                       "code/doc chunks with path and line range. Start here for 'how/where does X work'.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to look for, in words or identifiers."},
            "k": {"type": "integer", "description": "Number of results (1-15, default 8)."},
            "path_prefix": {"type": "string", "description": "Optional: only search under this directory."},
        }, "required": ["query"]},
    },
    {
        "name": "grep",
        "description": "Regex search over file contents (like ripgrep). Use for exact identifiers, "
                       "error strings, routes, config keys.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string", "description": "Python regular expression."},
            "path_glob": {"type": "string", "description": "Optional glob, e.g. 'src/**/*.ts' or '*.py'."},
            "ignore_case": {"type": "boolean", "description": "Default true."},
        }, "required": ["pattern"]},
    },
    {
        "name": "read_file",
        "description": f"Read lines of a file (numbered). At most {MAX_READ_LINES} lines per call; "
                       "page with start_line/end_line.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Repo-relative path."},
            "start_line": {"type": "integer", "description": "1-based, default 1."},
            "end_line": {"type": "integer", "description": "Inclusive."},
        }, "required": ["path"]},
    },
    {
        "name": "list_dir",
        "description": "List files and folders under a directory of the repo (indexed files only).",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Repo-relative directory, default root."},
            "depth": {"type": "integer", "description": "1-4, default 2."},
        }},
    },
    {
        "name": "find_symbol",
        "description": "Find where a function/class/method/type is defined. Accepts 'name' or 'Class.method'.",
        "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    },
    {
        "name": "find_references",
        "description": "Find usages of an identifier across the repo (word match, definitions excluded).",
        "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    },
    {
        "name": "repo_overview",
        "description": "Languages, frameworks, manifests, packages, entry points and top-level layout.",
        "parameters": {"type": "object", "properties": {}},
    },
]
TOOL_NAMES = frozenset(s["name"] for s in SCHEMAS)


class ToolError(ValueError):
    pass


def normalise_path(path: str) -> str:
    p = str(path).strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p.lstrip("/")


# Models often shorten argument names (seen live: read_file(end=...)); map them instead of failing.
ARG_ALIASES = {"start": "start_line", "end": "end_line", "line_start": "start_line", "line_end": "end_line",
               "file": "path", "filepath": "path", "file_path": "path", "q": "query", "symbol": "name"}


class Toolbox:
    def __init__(self, index: RepoIndex, top_k: int = 8) -> None:
        self.index = index
        self.top_k = top_k
        self.evidence: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._lines_cache: dict[str, list[str]] = {}

    # ------------------------------------------------------------------ dispatch
    def call(self, name: str, args: dict[str, Any] | None) -> dict[str, Any]:
        """Run a tool; never raises: errors come back as {'error': ...} for the model to read."""
        args = args or {}
        if name not in TOOL_NAMES:
            return {"error": f"Unknown tool {name!r}. Available: {sorted(TOOL_NAMES)}"}
        fn = getattr(self, f"_t_{name}")
        params = inspect.signature(fn).parameters
        args = {ARG_ALIASES.get(k, k): v for k, v in args.items() if v is not None}
        # extra arguments a model invents (seen live on read_file) are dropped, not fatal
        args = {k: v for k, v in args.items() if k in params}
        missing = [k for k, p in params.items() if p.default is inspect.Parameter.empty and k not in args]
        if missing:
            return {"error": f"{name} needs {', '.join(missing)}"}
        try:
            return fn(**args)
        except ToolError as exc:
            return {"error": str(exc)}
        except TypeError as exc:
            return {"error": f"Bad arguments for {name}: {exc}"}

    # ------------------------------------------------------------------ helpers
    def _lines(self, path: str) -> list[str]:
        path = normalise_path(path)
        if path not in self._lines_cache:
            if is_ignored(path) or resolve_inside(self.index.source.root, path) is None:
                raise ToolError(f"Access to {path!r} is not allowed (outside the repo, ignored, or a secret file)")
            text = self.index.read(path)
            if text is None:
                raise ToolError(f"{path!r} is not an indexed file. Use list_dir or search_code to find paths.")
            self._lines_cache[path] = split_lines(text)
        return self._lines_cache[path]

    def _see(self, path: str, start: int, end: int) -> None:
        self.evidence[path].append((start, end))

    # ------------------------------------------------------------------ tools
    def _t_search_code(self, query: str, k: int = 8, path_prefix: str | None = None) -> dict:
        k = max(1, min(int(k), 15))
        hits = self.index.search(str(query)[:500], k=k, path_prefix=path_prefix)
        for h in hits:
            self._see(h.chunk.path, h.chunk.start, h.chunk.end)
        return {"results": [h.to_dict(max_lines=45) for h in hits]}

    def _t_grep(self, pattern: str, path_glob: str | None = None, ignore_case: bool = True) -> dict:
        pattern = str(pattern)[:MAX_PATTERN]
        flags = re.IGNORECASE if ignore_case else 0
        try:
            rx = re.compile(pattern, flags)
        except re.error:
            rx = re.compile(re.escape(pattern), flags)
        matches, files_hit = [], set()
        for path in self.index.files:
            if path_glob and not (fnmatch.fnmatch(path, path_glob) or fnmatch.fnmatch(path.rsplit("/", 1)[-1], path_glob)):
                continue
            try:
                lines = self._lines(path)
            except ToolError:
                continue
            for i, line in enumerate(lines, 1):
                if len(line) < 2000 and rx.search(line):
                    matches.append({"path": path, "line": i, "text": line.strip()[:200]})
                    files_hit.add(path)
                    self._see(path, i, i)
                    if len(matches) >= MAX_GREP_RESULTS:
                        return {"matches": matches, "truncated": True}
        return {"matches": matches, "files": len(files_hit), "truncated": False}

    def _t_read_file(self, path: str, start_line: int = 1, end_line: int | None = None) -> dict:
        path = normalise_path(path)
        lines = self._lines(path)
        total = len(lines)
        start = max(1, int(start_line))
        end = min(total, int(end_line) if end_line else start + MAX_READ_LINES - 1, start + MAX_READ_LINES - 1)
        if start > total:
            raise ToolError(f"{path} has only {total} lines")
        self._see(path, start, end)
        width = len(str(end))
        body = "\n".join(f"{i:>{width}}| {lines[i - 1]}" for i in range(start, end + 1))
        return {"path": path, "start_line": start, "end_line": end, "total_lines": total, "content": body}

    def _t_list_dir(self, path: str = ".", depth: int = 2) -> dict:
        prefix = "" if path.strip("./") == "" else path.strip("/").rstrip("/") + "/"
        depth = max(1, min(int(depth), 4))
        entries: dict[str, int] = {}
        for f in self.index.files:
            if not f.startswith(prefix):
                continue
            parts = f[len(prefix):].split("/")
            key = "/".join(parts[:depth]) + ("/" if len(parts) > depth else "")
            entries[key] = entries.get(key, 0) + 1
        if not entries:
            raise ToolError(f"No indexed files under {path!r}")
        items = sorted(entries.items())[:300]
        return {"path": prefix or ".", "entries": [f"{k}  ({v} files)" if k.endswith("/") else k for k, v in items],
                "truncated": len(entries) > 300}

    def _t_find_symbol(self, name: str) -> dict:
        name = str(name).strip()
        syms = self.index.symbols
        found = [s for s in syms if s.qualname == name or s.name == name]
        if not found:
            found = [s for s in syms if s.qualname.endswith("." + name) or s.name.lower() == name.lower()]
        if not found:
            low = name.lower()
            found = [s for s in syms if low in s.qualname.lower()][:20]
        for s in found[:20]:
            self._see(s.path, s.start, s.end)
        return {"symbols": [{"name": s.qualname, "kind": s.kind, "path": s.path, "start": s.start, "end": s.end}
                            for s in found[:20]], "total": len(found)}

    def _t_find_references(self, name: str) -> dict:
        ident = re.sub(r"[^\w$]", "", str(name).split(".")[-1])
        if not ident:
            raise ToolError("name must be an identifier")
        defs = {(s.path, s.start) for s in self.index.symbols if s.name == ident}
        rx = re.compile(rf"(?<![\w$]){re.escape(ident)}(?![\w$])")
        refs = []
        for path in self.index.files:
            try:
                lines = self._lines(path)
            except ToolError:
                continue
            for i, line in enumerate(lines, 1):
                if (path, i) not in defs and len(line) < 2000 and rx.search(line):
                    refs.append({"path": path, "line": i, "text": line.strip()[:200]})
                    self._see(path, i, i)
                    if len(refs) >= MAX_GREP_RESULTS:
                        return {"references": refs, "truncated": True}
        return {"references": refs, "truncated": False}

    def _t_repo_overview(self) -> dict:
        return build_profile(self.index)

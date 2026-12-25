"""
Read-only tools the agent can call. There is no write or exec tool, so the agent is read-only by
construction; the checks here cover what it can *read*: only indexed files (never ignored or
secret files), only inside the repo root, with size caps so one call can't flood the context.

The Toolbox also records the exact lines it has shown the model ("evidence"), which is how answer
citations are verified afterwards. A line that was cut, capped or only named does not count as shown.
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
from codeagent.refs import occurrences
from codeagent.safety import is_ignored, resolve_inside

MAX_READ_LINES = 250
MAX_GREP_RESULTS = 60
MAX_PATTERN = 300
MAX_LINE = 1000  # characters shown of one line
MAX_RESULT_CHARS = 12_000  # what one tool call may put in front of the model
HIT_LINES = 45  # lines shown per search hit
PREVIEW_LINES = 5  # lines shown per find_symbol hit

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
        "description": "Who uses a function/class/identifier: calls, references and imports from the syntax tree, with "
                       "the enclosing function. Mentions in comments and strings are listed apart: they do not prove use.",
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


def _is_risky(pattern: str) -> bool:
    """Can this regex take exponential time? A repeat around another repeat or an alternation, or many open repeats."""
    try:
        from re import _parser as sre  # Python 3.11+
    except ImportError:
        import sre_parse as sre
    open_repeats = 0

    def walk(items, inside: bool) -> bool:
        nonlocal open_repeats
        for op, arg in items:
            name = str(op)
            if name in ("MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"):
                lo, hi, sub = arg
                varies = hi > 8 and hi != lo
                open_repeats += varies
                if (inside and hi != lo) or walk(sub, inside or varies):
                    return True
            elif name == "BRANCH":
                if inside or any(walk(branch, inside) for branch in arg[1]):
                    return True
            elif name == "SUBPATTERN":
                if walk(arg[-1], inside):
                    return True
            elif name in ("ASSERT", "ASSERT_NOT"):
                if walk(arg[1], inside):
                    return True
            elif name == "ATOMIC_GROUP" and walk(arg, inside):
                return True
            elif name.startswith("GROUPREF") and inside:
                return True
        return False

    return walk(sre.parse(pattern), False) or open_repeats > 3


def _glob(pattern: str) -> re.Pattern:
    """`src/**/*.ts` also matches `src/a.ts`; `*.py` matches in any folder."""
    pattern = normalise_path(pattern)
    return re.compile(fnmatch.translate(pattern) + "|" + fnmatch.translate(pattern.replace("**/", "")))


def coverage(cited: tuple[int, int], shown: list[tuple[int, int]], lines: list[str]) -> float:
    """Share of the cited, non-blank lines that were actually shown."""
    want = [i for i in range(cited[0], cited[1] + 1) if i <= len(lines) and lines[i - 1].strip()]
    return sum(any(s <= i <= e for s, e in shown) for i in want) / len(want) if want else 0.0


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
        if args is not None and not isinstance(args, dict):
            return {"error": "Arguments must be a JSON object"}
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
        except Exception as exc:  # noqa: BLE001 - whatever a model passes must not end the run
            return {"error": f"Bad arguments for {name}: {exc}"}

    # ------------------------------------------------------------------ helpers
    def _lines(self, path: str) -> list[str]:
        path = normalise_path(path)
        if path not in self._lines_cache:
            safe = self.index.__dict__.setdefault("_safe_paths", set())  # resolving is slow: once per file and index
            if path not in safe:
                in_memory = path in self.index.__dict__.get("_texts", {})  # already read: the disk is not touched again
                if is_ignored(path) or (not in_memory and resolve_inside(self.index.source.root, path) is None):
                    raise ToolError(f"Access to {path!r} is not allowed (outside the repo, ignored, or a secret file)")
                if path in self.index.files:
                    safe.add(path)
            text = self.index.read(path)
            if text is None:
                raise ToolError(f"{path!r} is not an indexed file. Use list_dir or search_code to find paths.")
            self._lines_cache[path] = split_lines(text)
        return self._lines_cache[path]

    def _see(self, path: str, start: int, end: int) -> None:
        self.evidence[path].append((start, end))

    def _show(self, path: str, start: int, end: int, budget: int = MAX_RESULT_CHARS) -> tuple[str, int]:
        """Numbered lines start..end that fit the budget, and the last line shown. Only those become evidence."""
        lines = self._lines(path)
        end = min(end, len(lines))
        width, out, used, last = len(str(end)), [], 0, start - 1
        for i in range(start, end + 1):
            text = lines[i - 1]
            row = f"{i:>{width}}| {text[:MAX_LINE]}" + (" …[line cut]" if len(text) > MAX_LINE else "")
            used += len(row) + 1
            if used > budget and out:
                break
            out.append(row)
            last = i
        if out:
            self._see(path, start, last)
        return "\n".join(out), last

    # ------------------------------------------------------------------ tools
    def _t_search_code(self, query: str, k: int = 8, path_prefix: str | None = None) -> dict:
        k = max(1, min(int(k), 15))
        hits = self.index.search(str(query)[:500], k=k, path_prefix=normalise_path(path_prefix) if path_prefix else None)
        results, budget = [], MAX_RESULT_CHARS
        for h in hits:
            c = h.chunk
            text, last = self._show(c.path, c.start, min(c.end, c.start + HIT_LINES - 1), budget)
            item = {"path": c.path, "start": c.start, "end": c.end, "symbol": c.symbol, "kind": c.kind, "text": text}
            if last < c.end:
                item["note"] = f"shown up to line {last}; read_file for the rest"
            results.append(item)
            budget -= len(text)
            if budget < 400:
                break
        return {"results": results}

    def _t_grep(self, pattern: str, path_glob: str | None = None, ignore_case: bool = True) -> dict:
        pattern = str(pattern)[:MAX_PATTERN]
        flags = re.IGNORECASE if ignore_case else 0
        try:
            rx = re.compile(pattern, flags)
            if _is_risky(pattern):
                raise ToolError("Pattern has nested or too many repeats, like (a+)+ or (a|b)*; simplify it")
        except re.error:
            rx = re.compile(re.escape(pattern), flags)
        matches, files_hit, budget = [], set(), MAX_RESULT_CHARS
        glob = _glob(path_glob) if path_glob else None
        for path in self.index.files:
            if glob and not (glob.match(path) or glob.match(path.rsplit("/", 1)[-1])):
                continue
            try:
                lines = self._lines(path)
            except ToolError:
                continue
            for i, line in enumerate(lines, 1):
                if rx.search(line, 0, MAX_LINE):
                    text = line.strip()[:200]
                    budget -= len(path) + len(text) + 40
                    if len(matches) >= MAX_GREP_RESULTS or budget < 0:
                        return {"matches": matches, "truncated": True}
                    matches.append({"path": path, "line": i, "text": text})
                    files_hit.add(path)
                    self._see(path, i, i)
        return {"matches": matches, "files": len(files_hit), "truncated": False}

    def _t_read_file(self, path: str, start_line: int = 1, end_line: int | None = None) -> dict:
        path = normalise_path(path)
        total = len(self._lines(path))
        start = max(1, int(start_line))
        end = min(total, int(end_line) if end_line else start + MAX_READ_LINES - 1, start + MAX_READ_LINES - 1)
        if start > total:
            raise ToolError(f"{path} has only {total} lines")
        body, last = self._show(path, start, max(start, end))
        out = {"path": path, "start_line": start, "end_line": last, "total_lines": total, "content": body}
        if last < end:
            out["note"] = f"cut at line {last} to stay within the size limit; continue from start_line={last + 1}"
        return out

    def _t_list_dir(self, path: str = ".", depth: int = 2) -> dict:
        path = normalise_path(path).rstrip("/")
        prefix = "" if path in ("", ".") else path + "/"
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
        out = []
        for n, s in enumerate(found[:20]):
            item = {"name": s.qualname, "kind": s.kind, "path": s.path, "start": s.start, "end": s.end}
            if n < 5:  # a location is not evidence of what the code does: show the first lines, cite only those
                item["preview"], _ = self._show(s.path, s.start, min(s.end, s.start + PREVIEW_LINES - 1), 1500)
            out.append(item)
        return {"symbols": out, "total": len(found)}

    def _t_find_references(self, name: str) -> dict:
        found = [o for o in occurrences(self.index, name) if o.kind != "def"]
        if not re.search(r"\w", str(name)):
            raise ToolError("name must be an identifier")
        uses = [o for o in found if o.kind not in ("comment", "string")]
        mentions = [o for o in found if o.kind in ("comment", "string")]
        shown = uses[:MAX_GREP_RESULTS]
        for o in [*shown, *mentions[:8]]:
            self._see(o.path, o.line, o.line)
        out = {"references": [o.to_dict() for o in shown], "calls": sum(o.kind == "call" for o in uses),
               "truncated": len(uses) > len(shown)}
        if mentions:
            out["only_mentioned_in_comments_or_strings"] = [o.to_dict() for o in mentions[:8]]
        return out

    def _t_repo_overview(self) -> dict:
        return build_profile(self.index)

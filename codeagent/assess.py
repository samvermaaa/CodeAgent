"""
`codeagent assess`: a deterministic codebase health report, optionally summarised by the LLM.

Everything here is computed from the index (no code from the repo is executed): size and
languages, complexity and long functions (tree-sitter), git hotspots (churn x complexity),
test footprint, project hygiene, and a rule-based scan for secrets and risky patterns.
Output as JSON, Markdown or SARIF 2.1.0 (GitHub code scanning).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from urllib.parse import quote

from codeagent.chunking import language_for
from codeagent.index import RepoIndex
from codeagent.llm.base import LLMClient
from codeagent.profile import build_profile, is_test_path
from codeagent.sources import SourceError, _git

LONG_FUNCTION_LINES = 80
COMPLEX_THRESHOLD = 15
_PLACEHOLDER = re.compile(r"your|xxx|changeme|example|dummy|placeholder|<|\$\{|\{\{|test|fake|sample|\*{3}", re.I)


@dataclass(frozen=True)
class Rule:
    id: str
    title: str
    severity: str  # high | medium | low
    pattern: re.Pattern
    langs: frozenset[str] | None  # None = every file
    help: str
    secret: bool = False


def _r(id, title, severity, pattern, langs, help, secret=False, flags=0) -> Rule:
    return Rule(id, title, severity, re.compile(pattern, flags), frozenset(langs) if langs else None, help, secret)


PY, JS, GO, JAVA, RUST = {"python"}, {"javascript", "typescript", "tsx"}, {"go"}, {"java"}, {"rust"}
RULES: tuple[Rule, ...] = (
    _r("secret.aws-key", "AWS access key", "high", r"\bAKIA[0-9A-Z]{16}\b", None, "Rotate the key and load it from the environment.", True),
    _r("secret.github-token", "GitHub token", "high", r"\bgh[pousr]_[A-Za-z0-9]{36,}\b", None, "Revoke the token; use a secret store.", True),
    _r("secret.slack-token", "Slack token", "high", r"\bxox[baprs]-[A-Za-z0-9-]{10,}", None, "Revoke the token; use a secret store.", True),
    _r("secret.private-key", "Private key", "high", r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY", None, "Remove the key from the repo and rotate it.", True),
    _r("secret.google-key", "Google API key", "high", r"\bAIza[0-9A-Za-z_-]{35}\b", None, "Restrict and rotate the key.", True),
    _r("secret.openai-key", "OpenAI-style API key", "high", r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{32,}", None, "Revoke the key; load it from the environment.", True),
    _r("secret.stripe-live", "Stripe live key", "high", r"\b[sr]k_live_[0-9a-zA-Z]{20,}", None, "Roll the key in the Stripe dashboard.", True),
    _r("secret.assignment", "Hard-coded credential", "medium",
       r"""(?i)\b(password|passwd|pwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)\b\s*[:=]\s*["']([^"'\s]{8,})["']""",
       None, "Read credentials from the environment or a secret manager.", True),
    _r("py.shell-true", "subprocess with shell=True", "high", r"subprocess\.\w+\(.*shell\s*=\s*True", PY, "Pass an argument list and drop shell=True."),
    _r("py.sql-format", "SQL built with string formatting", "high", r"""\.execute(?:many)?\(\s*(?:f["']|["'][^"']*["']\s*(?:%|\.format\())""", PY, "Use parameterised queries."),
    _r("py.eval", "eval/exec on dynamic input", "medium", r"(?<![\w.])(?:eval|exec)\(", PY, "Avoid eval/exec; parse data explicitly."),
    _r("py.pickle", "pickle deserialisation", "medium", r"\bpickle\.loads?\(", PY, "Never unpickle untrusted data; prefer JSON."),
    _r("py.yaml-load", "yaml.load without SafeLoader", "medium", r"\byaml\.load\((?!.*Safe)", PY, "Use yaml.safe_load."),
    _r("py.tls-off", "TLS verification disabled", "medium", r"\bverify\s*=\s*False\b", PY, "Keep certificate verification on."),
    _r("py.debug", "Debug mode enabled", "low", r"\.run\([^)]*debug\s*=\s*True", PY, "Disable debug outside development."),
    _r("py.weak-hash", "Weak hash (MD5/SHA1)", "low", r"\bhashlib\.(?:md5|sha1)\(", PY, "Use SHA-256+ (or bcrypt/argon2 for passwords)."),
    _r("js.eval", "eval / new Function", "high", r"(?<![\w.])eval\(|\bnew Function\(", JS, "Avoid dynamic code evaluation."),
    _r("js.inner-html", "Raw HTML injection sink", "medium", r"dangerouslySetInnerHTML|\.innerHTML\s*=|\.outerHTML\s*=", JS, "Sanitise HTML (e.g. DOMPurify) or render text."),
    _r("js.child-process", "Shell command execution", "medium", r"\b(?:execSync|exec)\(\s*[`'\"].*\$\{|child_process.*\bexec\(", JS, "Use execFile/spawn with an argument array."),
    _r("js.sql-template", "SQL built with template literal", "high", r"\.(?:query|execute|raw)\(\s*`[^`]*\b(?:SELECT|INSERT|UPDATE|DELETE)\b[^`]*\$\{", JS, "Use parameterised queries.", flags=re.I),
    _r("js.tls-off", "TLS verification disabled", "medium", r"rejectUnauthorized\s*:\s*false|NODE_TLS_REJECT_UNAUTHORIZED", JS, "Keep certificate verification on."),
    _r("go.tls-off", "TLS verification disabled", "medium", r"InsecureSkipVerify\s*:\s*true", GO, "Keep certificate verification on."),
    _r("go.sql-format", "SQL built with Sprintf", "high", r"""fmt\.Sprintf\(\s*"(?i:\s*(?:SELECT|INSERT|UPDATE|DELETE))""", GO, "Use query placeholders."),
    _r("go.shell", "Shell command execution", "medium", r"""exec\.Command\(\s*"(?:sh|bash|cmd)""", GO, "Call the binary directly with arguments."),
    _r("java.exec", "Runtime.exec", "medium", r"Runtime\.getRuntime\(\)\.exec\(", JAVA, "Use ProcessBuilder with an argument list."),
    _r("java.weak-hash", "Weak hash (MD5/SHA1)", "low", r"""MessageDigest\.getInstance\(\s*"(?:MD5|SHA-?1)""", JAVA, "Use SHA-256+."),
    _r("rust.unsafe", "unsafe block", "low", r"\bunsafe\s*\{", RUST, "Document the invariant that makes it sound."),
)
CODE_EXT = frozenset("py js jsx mjs ts tsx go rs java kt rb php cs swift c cc cpp h hpp scala".split())
TODO_RE = re.compile(r"\b(TODO|FIXME|HACK|XXX)\b")
COMMENT_PREFIXES = ("#", "//", "*", "/*", "--")


def _redact(line: str, secrets: list[tuple[int, int]]) -> str:
    for start, end in sorted(secrets, reverse=True):
        keep = 4 if end - start > 12 else 0
        line = line[:start + keep] + "••••••" + line[end:]
    return re.sub(r"([A-Za-z0-9_\-+/=]{4})[A-Za-z0-9_\-+/=]{8,}", r"\1••••••", line.strip())[:160]


def scan(index: RepoIndex) -> tuple[list[dict], list[dict]]:
    """Rule findings and TODO markers, with path:line evidence."""
    findings, todos = [], []
    for path in index.files:
        lang = language_for(path)
        text = index.read(path) or ""
        is_example = path.lower().endswith((".example", ".sample", ".template", ".md"))
        rules = [r for r in RULES if (r.langs is None or lang in r.langs) and not (r.secret and is_example)]
        for n, line in enumerate(text.split("\n"), 1):
            if len(line) > 1000:
                continue
            stripped = line.lstrip()
            if TODO_RE.search(line) and stripped.startswith(COMMENT_PREFIXES):
                todos.append({"path": path, "line": n, "text": stripped[:140]})
            first, secrets = len(findings), []
            for rule in rules:
                m = rule.pattern.search(line)
                if not m:
                    continue
                if not rule.secret and stripped.startswith(COMMENT_PREFIXES):
                    continue
                if rule.id == "secret.assignment" and _PLACEHOLDER.search(m.group(2)):
                    continue
                if rule.secret:
                    secrets.append(m.span(2 if rule.id == "secret.assignment" else 0))
                findings.append({"rule": rule.id, "title": rule.title, "severity": rule.severity, "path": path,
                                 "line": n, "snippet": stripped[:160],
                                 "help": rule.help, "in_tests": is_test_path(path)})
            if secrets:  # hidden in every finding on this line, whichever rule made it
                for f in findings[first:]:
                    f["snippet"] = _redact(line, secrets)
    order = {"high": 0, "medium": 1, "low": 2}
    findings.sort(key=lambda f: (order[f["severity"]], f["in_tests"], f["path"], f["line"]))
    return findings, todos


def git_churn(index: RepoIndex, max_commits: int = 1000) -> Counter[str]:
    root = index.source.root
    if not (root / ".git").exists() or (root / ".git" / "shallow").exists():
        return Counter()
    try:
        out = _git("log", f"-n{max_commits}", "--format=", "--name-only", "--no-renames", cwd=root, timeout=60)
    except (OSError, SourceError):
        return Counter()
    return Counter(p for p in out.splitlines() if p in index.files)


def assess(index: RepoIndex, llm: LLMClient | None = None) -> dict:
    profile = build_profile(index)
    funcs = [s for s in index.symbols if s.kind in ("function", "method")]
    complex_fns = sorted(funcs, key=lambda s: -s.complexity)[:15]
    long_fns = sorted((s for s in funcs if s.end - s.start + 1 > LONG_FUNCTION_LINES),
                      key=lambda s: s.start - s.end)[:15]
    max_cx: dict[str, int] = {}
    for s in funcs:
        max_cx[s.path] = max(max_cx.get(s.path, 1), s.complexity)
    churn = git_churn(index)
    hotspots = sorted(({"path": p, "commits": c, "max_complexity": max_cx.get(p, 1), "score": c * max_cx.get(p, 1)}
                       for p, c in churn.items() if c >= 2), key=lambda h: -h["score"])[:12]
    findings, todos = scan(index)
    files = list(index.files)
    test_files = [p for p in files if is_test_path(p)]
    code_files = [p for p in files if p.rsplit(".", 1)[-1] in CODE_EXT]
    names = {p.lower() for p in files}
    configs = "\n".join(index.read(p) or "" for p in files if p.rsplit("/", 1)[-1] in ("pyproject.toml", "setup.cfg", "tox.ini"))
    hygiene = {
        "readme": any(n.startswith("readme") for n in names),
        "license": any(n.split("/")[-1].startswith(("license", "licence", "copying")) and "/" not in n for n in names),
        "ci": any(n.startswith((".github/workflows/", ".gitlab-ci", ".circleci/")) for n in names),
        "dockerfile": any(n.split("/")[-1] == "dockerfile" for n in names),
        "contributing": any(n.split("/")[-1].startswith("contributing") for n in names),
        "lint_config": any(n.split("/")[-1] in (".eslintrc", ".eslintrc.json", ".eslintrc.js", "eslint.config.js",
                                                "eslint.config.mjs", "ruff.toml", ".flake8", "biome.json",
                                                ".golangci.yml", "clippy.toml", ".prettierrc") for n in names)
        or bool(re.search(r"(?m)^\[(?:tool\.(?:ruff|black|flake8|pylint|isort)|flake8|pylint)\b", configs)),
        "type_checking": any(n.split("/")[-1] in ("tsconfig.json", "mypy.ini", "pyrightconfig.json") for n in names)
        or bool(re.search(r"(?m)^\[(?:tool\.(?:mypy|pyright|basedpyright|ty|pyre)|mypy)\b", configs)),
    }
    sev = Counter(f["severity"] for f in findings if not f["in_tests"])
    report = {
        "repo": {"name": index.source.name, "commit": index.source.commit, "url": index.source.url},
        "profile": {k: profile[k] for k in ("languages", "frameworks", "monorepo", "packages", "entry_points")},
        "size": {"files": len(files), "lines": index.stats.get("lines"), "symbols": len(index.symbols),
                 "functions": len(funcs)},
        "complexity": {
            "functions_over_threshold": sum(s.complexity >= COMPLEX_THRESHOLD for s in funcs),
            "threshold": COMPLEX_THRESHOLD,
            "most_complex": [{"symbol": s.qualname, "path": s.path, "start": s.start, "end": s.end,
                              "complexity": s.complexity} for s in complex_fns],
            "long_functions": [{"symbol": s.qualname, "path": s.path, "start": s.start, "end": s.end,
                                "lines": s.end - s.start + 1} for s in long_fns],
        },
        "hotspots": hotspots,
        "tests": {"test_files": len(test_files), "code_files": len(code_files),
                  "ratio": round(len(test_files) / max(len(code_files) - len(test_files), 1), 3)},
        "hygiene": hygiene,
        "findings": findings[:200],
        "finding_counts": {"high": sev["high"], "medium": sev["medium"], "low": sev["low"],
                           "in_tests": sum(f["in_tests"] for f in findings)},
        "todos": {"count": len(todos), "sample": todos[:15]},
    }
    if llm is not None:
        report["summary"] = summarise(report, llm)
    return report


SUMMARY_PROMPT = """You are a principal engineer reviewing a codebase health report produced by static analysis. \
Write: (1) a 3-4 sentence executive summary of the codebase and its condition, (2) the five most valuable \
improvements, most important first, each citing the evidence as `path:line` from the report. Only use facts \
from the report. Markdown, under 300 words."""


def summarise(report: dict, llm: LLMClient) -> str:
    slim = {**report, "findings": report["findings"][:40]}
    resp = llm.chat([{"role": "system", "content": SUMMARY_PROMPT},
                     {"role": "user", "content": json.dumps(slim, ensure_ascii=False)[:60_000]}])
    return resp.content or ""


# ------------------------------------------------------------------------------------- renderers
def to_markdown(r: dict) -> str:
    repo = r["repo"]
    out = [f"# Codebase assessment: {repo['name']}", ""]
    if repo.get("commit"):
        out.append(f"Commit `{repo['commit'][:12]}`" + (f" · {repo['url']}" if repo.get("url") else ""))
        out.append("")
    if r.get("summary"):
        out += ["## Summary", "", r["summary"], ""]
    s, p = r["size"], r["profile"]
    langs = ", ".join(f"{k} {v:,}" for k, v in list(p["languages"].items())[:6])
    out += ["## Overview", "", f"- **{s['files']:,} files**, {s['lines']:,} lines, {s['functions']:,} functions",
            f"- Languages (lines): {langs}"]
    if p["frameworks"]:
        out.append(f"- Frameworks: {', '.join(p['frameworks'])}")
    if p["monorepo"]:
        out.append(f"- Monorepo with {len(p['packages'])} packages")
    fc = r["finding_counts"]
    out += [f"- Findings: **{fc['high']} high**, {fc['medium']} medium, {fc['low']} low (excluding tests)",
            f"- Tests: {r['tests']['test_files']} test files for {r['tests']['code_files']} code files",
            f"- TODO/FIXME markers: {r['todos']['count']}", ""]
    hy = r["hygiene"]
    out += ["## Project hygiene", "", " · ".join(f"{'✅' if v else '❌'} {k.replace('_', ' ')}" for k, v in hy.items()), ""]
    if r["findings"]:
        out += ["## Findings", "", "| Severity | Rule | Location | Snippet |", "|---|---|---|---|"]
        for f in r["findings"][:40]:
            snippet = f["snippet"].replace("|", "\\|").replace("`", "'")
            out.append(f"| {f['severity']} | {f['title']} | `{f['path']}:{f['line']}`{' (test)' if f['in_tests'] else ''} | `{snippet[:90]}` |")
        out.append("")
    cx = r["complexity"]
    out += ["## Most complex functions", "", f"{cx['functions_over_threshold']} functions have cyclomatic complexity ≥ {cx['threshold']}.", "",
            "| Function | Location | Complexity |", "|---|---|---|"]
    out += [f"| `{c['symbol']}` | `{c['path']}:{c['start']}-{c['end']}` | {c['complexity']} |" for c in cx["most_complex"][:10]]
    out.append("")
    if cx["long_functions"]:
        out += ["## Longest functions", "", "| Function | Location | Lines |", "|---|---|---|"]
        out += [f"| `{c['symbol']}` | `{c['path']}:{c['start']}-{c['end']}` | {c['lines']} |" for c in cx["long_functions"][:10]]
        out.append("")
    if r["hotspots"]:
        out += ["## Hotspots (churn × complexity)", "", "| File | Commits | Max complexity |", "|---|---|---|"]
        out += [f"| `{h['path']}` | {h['commits']} | {h['max_complexity']} |" for h in r["hotspots"][:10]]
        out.append("")
    return "\n".join(out)


def to_sarif(r: dict) -> dict:
    used = sorted({f["rule"] for f in r["findings"]})
    by_id = {rule.id: rule for rule in RULES}
    level = {"high": "error", "medium": "warning", "low": "note"}
    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{
            "tool": {"driver": {"name": "CodeAgent", "informationUri": "https://github.com/samvermaaa/CodeAgent",
                                "rules": [{"id": i, "shortDescription": {"text": by_id[i].title},
                                           "help": {"text": by_id[i].help},
                                           "defaultConfiguration": {"level": level[by_id[i].severity]}} for i in used]}},
            "results": [{"ruleId": f["rule"], "level": level[f["severity"]], "message": {"text": f"{f['title']}: {f['help']}"},
                         "locations": [{"physicalLocation": {"artifactLocation": {"uri": quote(f["path"])},
                                                             "region": {"startLine": f["line"]}}}]}
                        for f in r["findings"]],
        }],
    }


__all__ = ["assess", "scan", "to_markdown", "to_sarif", "RULES"]

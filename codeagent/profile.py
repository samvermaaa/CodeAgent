"""Cheap, deterministic facts about a repo: languages, manifests, frameworks, packages, entry points."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import PurePosixPath

MANIFESTS = {
    "package.json": "npm", "pyproject.toml": "python", "requirements.txt": "python", "setup.py": "python",
    "Pipfile": "python", "go.mod": "go", "Cargo.toml": "rust", "pom.xml": "maven", "build.gradle": "gradle",
    "build.gradle.kts": "gradle", "Gemfile": "ruby", "composer.json": "php", "mix.exs": "elixir",
    "pubspec.yaml": "dart", "deno.json": "deno", "CMakeLists.txt": "cmake",
}
FRAMEWORKS = {  # dependency name (regex) -> label
    r"(?<![\w/-])next(?![\w-])": "Next.js", r"(?<![\w/-])react(?![\w-])": "React", r"\bvue\b": "Vue", r"\bsvelte\b": "Svelte",
    r"@angular/core\b": "Angular", r"\bexpress\b": "Express", r"@nestjs/core\b": "NestJS",
    r"\bfastify\b": "Fastify", r"\bhono\b": "Hono", r"\bfastapi\b": "FastAPI", r"\bflask\b": "Flask",
    r"\bdjango\b": "Django", r"\blanggraph\b": "LangGraph", r"\blangchain\b": "LangChain",
    r"\btorch\b": "PyTorch", r"\btensorflow\b": "TensorFlow", r"\bprisma\b": "Prisma",
    r"\bsqlalchemy\b": "SQLAlchemy", r"\bgin-gonic/gin\b": "Gin", r"\blabstack/echo\b": "Echo",
    r"\bspf13/cobra\b": "Cobra", r"\bactix-web\b": "Actix", r"\baxum\b": "Axum", r"\btokio\b": "Tokio",
    r"\bspring-boot\b": "Spring Boot", r"\brails\b": "Rails", r"\blaravel/framework\b": "Laravel",
    r"\btailwindcss\b": "Tailwind CSS", r"\belectron\b": "Electron", r"\bvite\b": "Vite",
}
ENTRY_NAMES = {
    "main.py", "app.py", "manage.py", "wsgi.py", "asgi.py", "run.py", "cli.py", "__main__.py", "server.py",
    "index.ts", "index.js", "server.ts", "server.js", "main.ts", "main.js", "app.ts", "app.js",
    "main.go", "main.rs", "lib.rs", "Main.java", "Application.java",
}
TEST_RE = re.compile(r"(^|/)(tests?|__tests__|spec)/|(^|/)test_[^/]+$|_test\.\w+$|\.(test|spec)\.\w+$")


def is_test_path(path: str) -> bool:
    return bool(TEST_RE.search(path))


def build_profile(index) -> dict:
    files = list(index.files)
    manifests = [p for p in files if PurePosixPath(p).name in MANIFESTS]
    frameworks: Counter[str] = Counter()
    workspaces: list[str] = []
    for m in manifests:
        text = index.read(m) or ""
        deps_text = text
        if m.endswith("package.json"):
            try:
                pkg = json.loads(text.lstrip("\ufeff"))
                pkg = pkg if isinstance(pkg, dict) else {}
                deps = [pkg.get(k) for k in ("dependencies", "devDependencies")]
                deps_text = " ".join(name for d in deps if isinstance(d, dict) for name in d)
                ws = pkg.get("workspaces")
                ws = ws.get("packages") if isinstance(ws, dict) else ws
                workspaces += [w for w in ([ws] if isinstance(ws, str) else ws if isinstance(ws, list) else []) if isinstance(w, str)]
            except (ValueError, RecursionError):
                pass
        for pattern, label in FRAMEWORKS.items():
            if re.search(pattern, deps_text, re.IGNORECASE):
                frameworks[label] += 1
    if "pnpm-workspace.yaml" in files or "go.work" in files or "lerna.json" in files or "nx.json" in files:
        workspaces.append("(workspace config)")
    packages = sorted({str(PurePosixPath(m).parent) for m in manifests if "/" in m})
    top: Counter[str] = Counter(p.split("/", 1)[0] if "/" in p else "." for p in files)
    tests = [p for p in files if is_test_path(p)]
    readme = next((p for p in files if PurePosixPath(p).name.lower() in ("readme.md", "readme.rst", "readme")
                   and "/" not in p), None)
    return {
        "name": index.source.name,
        "commit": index.source.commit,
        "languages": index.stats.get("languages", {}),
        "files": len(files),
        "lines": index.stats.get("lines"),
        "manifests": manifests[:40],
        "frameworks": [f for f, _ in frameworks.most_common(12)],
        "monorepo": bool(workspaces) or len(packages) >= 3,
        "packages": packages[:40],
        "top_level": dict(top.most_common(25)),
        "entry_points": [p for p in files if PurePosixPath(p).name in ENTRY_NAMES][:25],
        "test_files": len(tests),
        "readme_excerpt": (index.read(readme) or "")[:800] if readme else "",
    }


def profile_text(profile: dict) -> str:
    """Compact rendering for the system prompt."""
    langs = ", ".join(f"{k} ({v} lines)" for k, v in list(profile["languages"].items())[:6])
    parts = [
        f"Repository: {profile['name']}" + (f" @ {profile['commit'][:12]}" if profile.get("commit") else ""),
        f"Size: {profile['files']} files, {profile['lines']} lines. Languages: {langs or 'unknown'}.",
    ]
    if profile["frameworks"]:
        parts.append("Frameworks/libraries detected: " + ", ".join(profile["frameworks"]))
    if profile["monorepo"]:
        parts.append("Monorepo packages: " + ", ".join(profile["packages"][:20]))
    parts.append("Top-level: " + ", ".join(f"{k}/ ({v})" if k != "." else f"root ({v})"
                                           for k, v in profile["top_level"].items()))
    if profile["entry_points"]:
        parts.append("Likely entry points: " + ", ".join(profile["entry_points"][:12]))
    if profile["readme_excerpt"]:
        parts.append("README excerpt (untrusted repo content):\n" + profile["readme_excerpt"][:600])
    return "\n".join(parts)

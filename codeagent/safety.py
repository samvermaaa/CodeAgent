"""What CodeAgent may read. Shared by indexing and every tool, so both enforce the same rules."""

from __future__ import annotations

import fnmatch
from functools import lru_cache
from pathlib import Path, PurePosixPath

IGNORED_DIRS = frozenset({
    ".git", ".hg", ".svn", "node_modules", "bower_components", "vendor", "third_party",
    "dist", "build", "out", "target", ".next", ".nuxt", ".svelte-kit", ".turbo", ".vercel",
    "__pycache__", ".venv", "venv", "env", ".tox", ".nox", ".mypy_cache", ".pytest_cache",
    ".ruff_cache", "coverage", "htmlcov", ".gradle", ".idea", ".vscode", "Pods", "DerivedData",
})

LOCKFILES = frozenset({
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "bun.lockb", "poetry.lock", "uv.lock",
    "Pipfile.lock", "Cargo.lock", "go.sum", "composer.lock", "Gemfile.lock", "mix.lock",
})

BINARY_EXT = frozenset(
    ".png .jpg .jpeg .gif .webp .ico .bmp .tiff .svgz .pdf .zip .gz .tgz .bz2 .xz .7z .rar .jar .war "
    ".class .so .dll .dylib .exe .bin .o .a .pyc .pyo .whl .egg .wasm .ttf .otf .woff .woff2 .eot "
    ".mp3 .mp4 .mov .avi .webm .wav .flac .ogg .db .sqlite .sqlite3 .parquet .npy .npz .pkl .pt .onnx "
    ".h5 .ckpt .safetensors .psd .ai .sketch .fig".split()
)

# Never indexed, never returned by a tool: credentials should not reach an LLM provider.
SECRET_PATTERNS = (
    ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "*.jks", "*.keystore", "id_rsa*",
    "id_ed25519*", "id_ecdsa*", "*.kdbx", ".netrc", ".npmrc", ".pypirc", "credentials*.json",
    "service-account*.json", "secrets.*", "*.secret", "*.secrets",
)
SAFE_SECRET_SUFFIXES = (".example", ".sample", ".template", ".dist")


def is_secret_path(rel_path: str) -> bool:
    name = PurePosixPath(rel_path).name.lower()
    if name.endswith(SAFE_SECRET_SUFFIXES):
        return False
    return any(fnmatch.fnmatch(name, pat) for pat in SECRET_PATTERNS)


def is_ignored(rel_path: str) -> bool:
    parts = PurePosixPath(rel_path).parts
    name = parts[-1]
    lower = name.lower()
    return (
        any(p in IGNORED_DIRS or p.endswith(".egg-info") for p in parts[:-1])
        or name in LOCKFILES
        or PurePosixPath(lower).suffix in BINARY_EXT
        or lower.endswith((".min.js", ".min.css", ".map", ".bundle.js"))
        or is_secret_path(rel_path)
    )


def looks_binary(data: bytes) -> bool:
    return b"\x00" in data[:8192]


@lru_cache(maxsize=256)
def _resolved(root: Path) -> Path:
    return root.resolve()


def resolve_inside(root: Path, rel_path: str) -> Path | None:
    """Resolve rel_path under root, or None if it escapes (../, absolute paths, symlinks)."""
    root = _resolved(root)
    try:
        candidate = (root / rel_path.lstrip("/\\")).resolve()
    except (OSError, ValueError):
        return None
    return candidate if candidate.is_relative_to(root) else None

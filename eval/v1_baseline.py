"""
Faithful re-implementation of CodeAgent v1's retrieval (commit d60785d), used as the eval baseline.

v1: only .py/.md/.json files; Python split at top-level defs via `ast` (decorators and module code
dropped), everything else via a 500-character RecursiveCharacterTextSplitter (50 overlap);
all-MiniLM-L6-v2 embeddings in Chroma; plain vector top-k.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

EXCLUDED_PARTS = {"config.json", "client.json", ".git", "__pycache__", "venv", ".venv", "node_modules"}
ALLOWED = {".py", ".md", ".json"}


def _fallback(text: str, path: str) -> list[tuple[str, str]]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50, length_function=len)
    return [(path, c) for c in splitter.split_text(text)]


def chunks(root: Path) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix not in ALLOWED or any(part in EXCLUDED_PARTS for part in p.parts):
            continue
        rel = p.relative_to(root).as_posix()
        text = p.read_text(encoding="utf-8", errors="replace")
        if p.suffix != ".py":
            out += _fallback(text, rel)
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            out += _fallback(text, rel)
            continue
        lines = text.splitlines(keepends=True)
        nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        if not nodes:
            out += _fallback(text, rel)
            continue
        for n in nodes:
            body = "".join(lines[n.lineno - 1 : n.end_lineno])
            if len(body.strip()) < 20:
                continue
            out += _fallback(body, rel) if len(body) > 3000 else [(rel, body)]
    return out


class V1Retriever:
    def __init__(self, root: Path) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.items = chunks(root)
        texts = [t for _, t in self.items] or [""]
        self.vectors = self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)

    def search(self, query: str, k: int = 10) -> list[str]:
        if not self.items:
            return []
        q = self.model.encode([query], normalize_embeddings=True)[0]
        order = np.argsort(-(self.vectors @ q))[: k * 4]
        return [self.items[i][0] for i in order]

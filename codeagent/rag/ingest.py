"""
RAG ingestion pipeline for CodeAgent.

Walks the FounderOS clone, splits .py files by AST function/class boundaries,
falls back to recursive character splitting for other file types, and returns
LangChain Document objects ready for embedding.
"""

from __future__ import annotations

import ast
import json
import logging
from pathlib import Path
from typing import Iterator

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from codeagent.config import Settings, get_settings

logger = logging.getLogger(__name__)

EXCLUDED_PATH_PARTS = {
    "config.json",
    "client.json",
    ".git",
    "__pycache__",
    "venv",
    ".venv",
    "node_modules",
}
ALLOWED_EXTENSIONS = {".py", ".md", ".json"}
EXCLUDED_JSON_NAMES = {"config.json", "client.json"}


def _should_include(path: Path) -> bool:
    """Return True if the file should be indexed."""
    if path.suffix not in ALLOWED_EXTENSIONS:
        return False
    if path.name in EXCLUDED_JSON_NAMES:
        return False
    for part in path.parts:
        if part in EXCLUDED_PATH_PARTS:
            return False
    return True


def _iter_repo_files(repo_path: Path) -> Iterator[Path]:
    """Yield indexable files under the repo root."""
    for path in repo_path.rglob("*"):
        if path.is_file() and _should_include(path):
            yield path


def _chunk_python(source: str, file_path: str, chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split Python source by top-level function and class definitions."""
    documents: list[Document] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return _chunk_fallback(source, file_path, chunk_size, chunk_overlap, "code")

    lines = source.splitlines(keepends=True)
    nodes: list[tuple[int, int, str]] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = node.lineno - 1
            end = node.end_lineno or node.lineno
            chunk_text = "".join(lines[start:end])
            nodes.append((start + 1, end, chunk_text))

    if not nodes:
        return _chunk_fallback(source, file_path, chunk_size, chunk_overlap, "code")

    for start_line, end_line, chunk_text in nodes:
        if len(chunk_text.strip()) < 20:
            continue
        if len(chunk_text) > chunk_size * 6:
            documents.extend(
                _chunk_fallback(chunk_text, file_path, chunk_size, chunk_overlap, "code", start_line)
            )
        else:
            documents.append(
                Document(
                    page_content=chunk_text,
                    metadata={
                        "file_path": file_path,
                        "chunk_type": "code",
                        "start_line": start_line,
                        "end_line": end_line,
                    },
                )
            )
    return documents


def _chunk_fallback(
    text: str,
    file_path: str,
    chunk_size: int,
    chunk_overlap: int,
    chunk_type: str,
    base_line: int = 1,
) -> list[Document]:
    """Recursive character splitter fallback for non-Python or oversized chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    chunks = splitter.split_text(text)
    documents: list[Document] = []
    cursor = base_line
    for chunk in chunks:
        line_count = chunk.count("\n") + 1
        documents.append(
            Document(
                page_content=chunk,
                metadata={
                    "file_path": file_path,
                    "chunk_type": chunk_type,
                    "start_line": cursor,
                    "end_line": cursor + line_count - 1,
                },
            )
        )
        cursor += max(line_count - chunk_overlap, 1)
    return documents


def _chunk_file(path: Path, repo_path: Path, settings: Settings) -> list[Document]:
    """Chunk a single file into Documents."""
    rel_path = str(path.relative_to(repo_path)).replace("\\", "/")
    text = path.read_text(encoding="utf-8", errors="replace")

    if path.suffix == ".py":
        return _chunk_python(text, rel_path, settings.chunk_size, settings.chunk_overlap)

    chunk_type = "doc" if path.suffix == ".md" else "code"
    return _chunk_fallback(text, rel_path, settings.chunk_size, settings.chunk_overlap, chunk_type)


def ingest_repo(settings: Settings | None = None, force: bool = False) -> list[Document]:
    """
    Ingest all eligible files from the FounderOS repo.

    Args:
        settings: Optional settings override.
        force: Unused here; kept for CLI compatibility.

    Returns:
        List of LangChain Document objects with metadata.
    """
    settings = settings or get_settings()
    repo_path = settings.repo_path

    if not repo_path.exists():
        raise FileNotFoundError(f"Repo path does not exist: {repo_path}")

    documents: list[Document] = []
    for file_path in _iter_repo_files(repo_path):
        try:
            docs = _chunk_file(file_path, repo_path, settings)
            documents.extend(docs)
        except Exception as exc:
            logger.warning("Failed to chunk %s: %s", file_path, exc)

    logger.info("Ingested %d chunks from %s", len(documents), repo_path)
    return documents

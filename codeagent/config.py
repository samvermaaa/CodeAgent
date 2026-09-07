"""
Central configuration for CodeAgent.

Loads environment variables via python-dotenv and exposes typed settings
used by RAG ingestion, the LLM client factory, and the FastAPI layer.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")
DEFAULT_REPO_PATH = PROJECT_ROOT.parent / "data" / "FounderOS"
DEFAULT_CHROMA_PATH = PROJECT_ROOT / "chroma_db"


@dataclass(frozen=True)
class Settings:
    """Runtime settings resolved from environment variables."""

    repo_path: Path
    chroma_path: Path
    llm_provider: str
    gemini_api_key: str
    openai_api_key: str
    openai_base_url: str | None
    gemini_model: str
    openai_model: str
    embedding_provider: str
    embedding_model: str
    reindex_api_key: str
    chunk_size: int
    chunk_overlap: int
    top_k: int

    @classmethod
    def from_env(cls) -> Settings:
        repo_raw = os.getenv("REPO_PATH", str(DEFAULT_REPO_PATH))
        chroma_raw = os.getenv("CHROMA_PATH", str(DEFAULT_CHROMA_PATH))
        repo_path = Path(repo_raw)
        chroma_path = Path(chroma_raw)
        if not repo_path.is_absolute():
            repo_path = (PROJECT_ROOT / repo_path).resolve()
        else:
            repo_path = repo_path.resolve()
        if not chroma_path.is_absolute():
            chroma_path = (PROJECT_ROOT / chroma_path).resolve()
        else:
            chroma_path = chroma_path.resolve()

        return cls(
            repo_path=repo_path,
            chroma_path=chroma_path,
            llm_provider=os.getenv("LLM_PROVIDER", "gemini").lower(),
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_base_url=os.getenv("OPENAI_BASE_URL") or None,
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite"),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            embedding_provider=os.getenv("EMBEDDING_PROVIDER", "sentence-transformers"),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            reindex_api_key=os.getenv("REINDEX_API_KEY", "dev-reindex-key"),
            chunk_size=int(os.getenv("CHUNK_SIZE", "500")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "50")),
            top_k=int(os.getenv("TOP_K", "3")),
        )


def get_settings() -> Settings:
    """Return cached-friendly settings instance."""
    return Settings.from_env()

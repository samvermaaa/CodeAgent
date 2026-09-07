"""
ChromaDB vector store wrapper for CodeAgent.

Persists embeddings to disk and exposes similarity search used by RAG retrieval
and the search_codebase tool. Embedding backend is swappable via config.
"""

from __future__ import annotations

import logging
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from codeagent.config import Settings, get_settings
from codeagent.rag.ingest import ingest_repo

logger = logging.getLogger(__name__)

COLLECTION_NAME = "founderos_codebase"


class SentenceTransformerEmbeddings(Embeddings):
    """Local sentence-transformers embedding backend."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode(texts, show_progress_bar=False).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._model.encode([text], show_progress_bar=False)[0].tolist()


class OpenAIEmbeddingsWrapper(Embeddings):
    """OpenAI embeddings backend (optional, config-driven)."""

    def __init__(self, model_name: str, api_key: str) -> None:
        from langchain_openai import OpenAIEmbeddings

        self._embeddings = OpenAIEmbeddings(model=model_name, api_key=api_key)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embeddings.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embeddings.embed_query(text)


def build_embeddings(settings: Settings) -> Embeddings:
    """Factory for swappable embedding providers."""
    provider = settings.embedding_provider.lower()
    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY required for openai embeddings")
        return OpenAIEmbeddingsWrapper(settings.embedding_model, settings.openai_api_key)
    return SentenceTransformerEmbeddings(settings.embedding_model)


class VectorStore:
    """Persistent Chroma vector store for the FounderOS codebase."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.chroma_path.mkdir(parents=True, exist_ok=True)
        self.embeddings = build_embeddings(self.settings)
        self._store = self._load_or_create()

    def _load_or_create(self) -> Chroma:
        client = chromadb.PersistentClient(
            path=str(self.settings.chroma_path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        return Chroma(
            client=client,
            collection_name=COLLECTION_NAME,
            embedding_function=self.embeddings,
        )

    def reindex(self) -> int:
        """Force rebuild of the vector index from the repo."""
        documents = ingest_repo(self.settings)
        try:
            self._store.delete_collection()
        except Exception:
            pass
        self._store = self._load_or_create()
        if documents:
            self._store.add_documents(documents)
        logger.info("Reindexed %d documents", len(documents))
        return len(documents)

    def ensure_index(self, force: bool = False) -> None:
        """Build index if collection is empty or force flag is set."""
        if force:
            self.reindex()
            return
        count = self._store._collection.count()  # noqa: SLF001
        if count == 0:
            self.reindex()

    def similarity_search(self, query: str, k: int | None = None) -> list[Document]:
        """Return top-k similar document chunks."""
        k = k or self.settings.top_k
        return self._store.similarity_search(query, k=k)

    def search_with_scores(self, query: str, k: int | None = None) -> list[dict[str, Any]]:
        """Return top-k chunks formatted for tool/API consumption."""
        k = k or self.settings.top_k
        results = self._store.similarity_search_with_score(query, k=k)
        formatted: list[dict[str, Any]] = []
        for doc, score in results:
            formatted.append(
                {
                    "file_path": doc.metadata.get("file_path", "unknown"),
                    "chunk_type": doc.metadata.get("chunk_type", "code"),
                    "start_line": doc.metadata.get("start_line"),
                    "end_line": doc.metadata.get("end_line"),
                    "content": doc.page_content,
                    "score": float(score),
                }
            )
        return formatted

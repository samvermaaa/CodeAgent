"""Pluggable embedding backends. All return L2-normalised float32 rows so dot product = cosine."""

from __future__ import annotations

import importlib.util
from functools import lru_cache

import numpy as np

from codeagent.config import Settings

DEFAULT_LOCAL_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # best MRR@10 in eval/results/retrieval.md, 3x faster to index than bge-small
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _normalise(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)


class Embedder:
    name: str
    dim: int

    def embed(self, texts: list[str], is_query: bool) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class LocalEmbedder(Embedder):
    """sentence-transformers on CPU/GPU (install the `local` extra)."""

    def __init__(self, model: str) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model)
        self.name = f"local:{model}"
        self.dim = self._model.get_sentence_embedding_dimension()
        self._prefix = BGE_QUERY_PREFIX if "bge-" in model.lower() else ""

    def embed(self, texts: list[str], is_query: bool) -> np.ndarray:
        if is_query and self._prefix:
            texts = [self._prefix + t for t in texts]
        return _normalise(self._model.encode(texts, batch_size=32, show_progress_bar=False))


class OpenAIEmbedder(Embedder):
    def __init__(self, model: str, api_key: str, base_url: str | None) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._model = model
        self.name = f"openai:{model}"
        self.dim = len(self.embed(["dimension probe"], is_query=True)[0])

    def embed(self, texts: list[str], is_query: bool) -> np.ndarray:
        texts = [t[:24_000] for t in texts]  # stay under the per-input token limit
        resp = self._client.embeddings.create(model=self._model, input=texts)
        return _normalise([d.embedding for d in resp.data])


class GeminiEmbedder(Embedder):
    def __init__(self, model: str, api_key: str) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model = model
        self.name = f"gemini:{model}"
        self.dim = len(self.embed(["dimension probe"], is_query=True)[0])

    def embed(self, texts: list[str], is_query: bool) -> np.ndarray:
        from google.genai import types

        task = "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"
        out = []
        for b in range(0, len(texts), 100):  # API batch limit
            resp = self._client.models.embed_content(
                model=self._model, contents=[t[:8000] for t in texts[b : b + 100]],
                config=types.EmbedContentConfig(task_type=task, output_dimensionality=768),
            )
            out.extend(e.values for e in resp.embeddings)
        return _normalise(out)


@lru_cache(maxsize=4)
def _cached(kind: str, model: str, key: str, base_url: str | None) -> Embedder:
    if kind == "local":
        return LocalEmbedder(model)
    if kind == "openai":
        return OpenAIEmbedder(model, key, base_url)
    return GeminiEmbedder(model, key)


def get_embedder(settings: Settings) -> Embedder | None:
    kind = settings.embedder
    if kind == "auto":
        kind = "local" if importlib.util.find_spec("sentence_transformers") else "none"
    if kind == "none":
        return None
    if kind == "local":
        return _cached("local", settings.embedding_model or DEFAULT_LOCAL_MODEL, "", None)
    if kind == "openai":
        return _cached("openai", settings.embedding_model or "text-embedding-3-small",
                       settings.openai_api_key, settings.openai_base_url)
    if kind == "gemini":
        return _cached("gemini", settings.embedding_model or "gemini-embedding-001", settings.gemini_api_key, None)
    raise ValueError(f"Unknown EMBEDDER={kind!r} (use auto, none, local, openai or gemini)")

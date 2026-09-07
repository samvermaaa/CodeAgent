"""
FastAPI HTTP wrapper for CodeAgent.

Exposes POST /query, GET /health, and GET /reindex (API-key protected).
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import Depends, FastAPI, Header, HTTPException

from codeagent.api.schemas import HealthResponse, QueryRequest, QueryResponse, ReindexResponse
from codeagent.config import get_settings
from codeagent.graph.build_graph import run_query
from codeagent.rag.vectorstore import VectorStore

logger = logging.getLogger(__name__)

_vectorstore: VectorStore | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Ensure vector index exists on startup."""
    global _vectorstore
    settings = get_settings()
    _vectorstore = VectorStore(settings)
    _vectorstore.ensure_index()
    logger.info("CodeAgent ready — repo=%s chroma=%s", settings.repo_path, settings.chroma_path)
    yield


app = FastAPI(title="CodeAgent", description="Agentic RAG assistant over FounderOS", lifespan=lifespan)


def _verify_reindex_key(x_api_key: str | None = Header(default=None)) -> None:
    settings = get_settings()
    if x_api_key != settings.reindex_api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse()


@app.post("/query", response_model=QueryResponse)
def query(body: QueryRequest) -> QueryResponse:
    result = run_query(body.question, vectorstore=_vectorstore)
    return QueryResponse(**result)


@app.get("/reindex", response_model=ReindexResponse, dependencies=[Depends(_verify_reindex_key)])
def reindex() -> ReindexResponse:
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = VectorStore(get_settings())
    count = _vectorstore.reindex()
    return ReindexResponse(status="ok", documents_indexed=count)

"""
Pydantic request/response schemas for the CodeAgent FastAPI layer.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question about FounderOS")


class QueryResponse(BaseModel):
    answer: str
    route_taken: str
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float


class HealthResponse(BaseModel):
    status: str = "ok"


class ReindexResponse(BaseModel):
    status: str
    documents_indexed: int

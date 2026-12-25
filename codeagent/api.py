"""
HTTP API (FastAPI). Stateless per request apart from an in-process index cache, so it runs the same
under uvicorn, Docker or a serverless function.

Callers may bring their own LLM key per request (headers X-LLM-Provider / X-LLM-Key / X-LLM-Model);
it is used for that request only and never stored or logged.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import OrderedDict, defaultdict, deque
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from codeagent import __version__
from codeagent.config import Settings, get_settings
from codeagent.index import RepoIndex, get_index, is_stale
from codeagent.llm import LLMError, create_llm
from codeagent.sources import SourceError

logger = logging.getLogger("codeagent.api")
app = FastAPI(title="CodeAgent API", version=__version__,
              description="Agentic RAG over any codebase: index a repo, ask cited questions, assess its health.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"],
                   allow_headers=["Authorization", "Content-Type", "X-LLM-Provider", "X-LLM-Key", "X-LLM-Model"])

# ------------------------------------------------------------------------------- shared state
_CACHE: OrderedDict[str, RepoIndex] = OrderedDict()
_CACHE_MAX = 6
_LOCK = threading.Lock()
_BUILD_LOCKS = [threading.Lock() for _ in range(64)]  # shared by hash, so the list never grows
_HITS: defaultdict[str, deque] = defaultdict(deque)
REQUEST_BUDGET_S = 240
TRUST_PROXY = bool(os.environ.get("VERCEL") or os.environ.get("CODEAGENT_TRUST_PROXY"))
VERIFY_BUDGET_S = 110  # hosted functions stop at 300 s; the agent itself needs part of that
RATE_LIMIT, RATE_WINDOW = 30, 600  # shortcut: per-process limiter; use Redis/Upstash when running many instances


def _index(source: str, settings: Settings, refresh: bool = False) -> RepoIndex:
    with _BUILD_LOCKS[hash(source) % len(_BUILD_LOCKS)]:  # concurrent requests for one repo build it once
        with _LOCK:
            cached = _CACHE.get(source)
            if cached is not None:
                _CACHE.move_to_end(source)
        if cached is not None and not refresh and not is_stale(cached, settings):
            return cached
        try:
            idx = get_index(source, settings, refresh=refresh)
        except SourceError as exc:
            raise HTTPException(400, str(exc)) from exc
        with _LOCK:
            _CACHE[source] = idx
            while len(_CACHE) > _CACHE_MAX:
                _CACHE.popitem(last=False)
        return idx


def require_auth(authorization: str | None = Header(default=None)) -> None:
    key = get_settings().api_key
    if key and authorization != f"Bearer {key}":
        raise HTTPException(401, "Missing or invalid bearer token")


def rate_limit(request: Request) -> None:
    ip = request.client.host if request.client else "?"
    if TRUST_PROXY:  # anyone can send this header, so it counts only behind a proxy that overwrites it
        ip = (request.headers.get("x-forwarded-for") or ip).split(",")[0].strip()
    now = time.time()
    if len(_HITS) > 5_000:
        for old in [k for k, h in _HITS.items() if not h or h[-1] < now - RATE_WINDOW]:
            _HITS.pop(old, None)
    hits = _HITS[ip]
    while hits and hits[0] < now - RATE_WINDOW:
        hits.popleft()
    if len(hits) >= RATE_LIMIT:
        raise HTTPException(429, f"Rate limit: {RATE_LIMIT} questions per {RATE_WINDOW // 60} minutes")
    hits.append(now)


def llm_settings(x_llm_provider: str | None = Header(default=None), x_llm_key: str | None = Header(default=None),
                 x_llm_model: str | None = Header(default=None)) -> Settings:
    s = get_settings()
    if x_llm_provider and x_llm_provider not in ("gemini", "openai", "anthropic"):
        raise HTTPException(400, "X-LLM-Provider must be gemini, openai or anthropic")
    if x_llm_key and not x_llm_provider:
        raise HTTPException(400, "X-LLM-Key needs X-LLM-Provider")
    return s.with_llm(x_llm_provider, x_llm_key, x_llm_model)


def _llm(settings: Settings):
    try:
        llm = create_llm(settings)
        llm.give_up_at = time.monotonic() + REQUEST_BUDGET_S
        return llm
    except (ValueError, ImportError) as exc:
        raise HTTPException(400, f"LLM not configured: {exc}. Pass X-LLM-Provider and X-LLM-Key.") from exc


# ------------------------------------------------------------------------------------ schemas
Source = Field(..., min_length=2, max_length=300, description="git URL, GitHub owner/repo[@ref], or local path")


class IndexRequest(BaseModel):
    source: str = Source
    refresh: bool = False


class SearchRequest(BaseModel):
    source: str = Source
    query: str = Field(..., min_length=1, max_length=500)
    k: int = Field(8, ge=1, le=25)
    mode: Literal["auto", "bm25", "dense", "hybrid"] = "auto"


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=12_000)


class AskRequest(BaseModel):
    source: str = Source
    question: str = Field(..., min_length=1, max_length=4000)
    history: list[Turn] = Field(default_factory=list, max_length=16)
    max_steps: int = Field(8, ge=1, le=12)
    verify: bool = Field(True, description="Check every statement against the code and correct wrong ones")


class VerifyRequest(BaseModel):
    source: str = Source
    text: str = Field(..., min_length=1, max_length=20_000, description="An AI answer, README section, PR text...")


class AssessRequest(BaseModel):
    source: str = Source
    format: Literal["json", "md", "sarif"] = "json"
    summary: bool = False


# ----------------------------------------------------------------------------------- routes
@app.exception_handler(LLMError)
def _llm_error(_: Request, exc: LLMError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)[:400]}, status_code=502)


@app.get("/api/health")
def health() -> dict[str, Any]:
    s = get_settings()
    configured = bool({"gemini": s.gemini_api_key, "openai": s.openai_api_key,
                       "anthropic": s.anthropic_api_key}.get(s.llm_provider))
    return {"status": "ok", "version": __version__, "llm": {"provider": s.llm_provider, "model": s.model,
            "configured": configured}, "embedder": s.embedder, "auth": bool(s.api_key)}


@app.post("/api/index", dependencies=[Depends(require_auth)])
def index_repo(body: IndexRequest) -> dict[str, Any]:
    return _index(body.source, get_settings(), refresh=body.refresh).summary()


@app.post("/api/search", dependencies=[Depends(require_auth)])
def search(body: SearchRequest) -> dict[str, Any]:
    idx = _index(body.source, get_settings())
    try:
        hits = idx.search(body.query, k=body.k, mode=body.mode)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"repo": idx.summary(), "results": [h.to_dict() for h in hits]}


@app.post("/api/ask", dependencies=[Depends(require_auth), Depends(rate_limit)])
def ask(body: AskRequest, settings: Settings = Depends(llm_settings)) -> dict[str, Any]:
    from codeagent.agent import ask as run

    idx = _index(body.source, get_settings())
    result = run(body.question, idx, _llm(settings), body.max_steps, [t.model_dump() for t in body.history],
                 verify=body.verify)
    return {"repo": idx.summary(), **result.to_dict()}


@app.post("/api/verify", dependencies=[Depends(require_auth), Depends(rate_limit)])
def verify(body: VerifyRequest, settings: Settings = Depends(llm_settings)) -> dict[str, Any]:
    """Check each statement in `text` against the code: supported, contradicted, miscited or unproven."""
    from codeagent.verify import Verifier

    llm = _llm(settings)
    return Verifier(_index(body.source, get_settings()), llm, budget_s=VERIFY_BUDGET_S).check(body.text).to_dict()


@app.post("/api/verify/stream", dependencies=[Depends(require_auth), Depends(rate_limit)])
def verify_stream(body: VerifyRequest, settings: Settings = Depends(llm_settings)) -> StreamingResponse:
    """Server-sent events: repo, claims, verdict (a later one for the same id replaces it), report, done."""
    from codeagent.verify import Verifier

    llm = _llm(settings)

    def events():
        yield {"type": "status", "text": "Indexing repository…"}
        idx = _index(body.source, get_settings())
        yield {"type": "repo", "repo": idx.summary()}
        for ev in Verifier(idx, llm, budget_s=VERIFY_BUDGET_S).stream(body.text):
            yield {k: v for k, v in ev.items() if not k.startswith("_")}
        yield {"type": "done"}

    return _stream(events)


@app.post("/api/ask/stream", dependencies=[Depends(require_auth), Depends(rate_limit)])
def ask_stream(body: AskRequest, settings: Settings = Depends(llm_settings)) -> StreamingResponse:
    """Server-sent events: repo, tool_call, tool_result, thought, answer, claims, verdict, done (or error)."""
    from codeagent.agent import stream_agent

    llm = _llm(settings)  # fail fast with a normal HTTP error if no key

    def events():
        yield {"type": "status", "text": "Indexing repository…"}
        idx = _index(body.source, get_settings())
        yield {"type": "repo", "repo": idx.summary()}
        yield from stream_agent(body.question, idx, llm, body.max_steps, [t.model_dump() for t in body.history],
                                verify=body.verify, verify_budget_s=VERIFY_BUDGET_S)

    return _stream(events)


def _stream(events) -> StreamingResponse:
    """Run a generator of events as SSE; a failure becomes an `error` event instead of a cut connection."""
    def run():
        try:
            for ev in events():
                yield _sse(ev)
        except HTTPException as exc:
            yield _sse({"type": "error", "message": exc.detail})
        except (LLMError, SourceError) as exc:
            yield _sse({"type": "error", "message": str(exc)[:400]})
        except Exception:  # noqa: BLE001 - surface as an event; details stay in server logs
            logger.exception("stream failed")
            yield _sse({"type": "error", "message": "Internal error while working on this"})

    return StreamingResponse(run(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"


@app.post("/api/assess", dependencies=[Depends(require_auth)])
def assess_repo(body: AssessRequest, settings: Settings = Depends(llm_settings)) -> Any:
    from codeagent import assess as A

    idx = _index(body.source, get_settings())
    report = A.assess(idx, _llm(settings) if body.summary else None)
    if body.format == "md":
        return {"markdown": A.to_markdown(report)}
    return A.to_sarif(report) if body.format == "sarif" else report


@app.get("/api/file", dependencies=[Depends(require_auth)])
def read_file(source: str, path: str, start: int = 1, end: int | None = None) -> dict[str, Any]:
    """Lines of an indexed file, for the UI's citation viewer (same access rules as the agent's tools)."""
    from codeagent.tools import Toolbox

    idx = _index(source, get_settings())
    result = Toolbox(idx).call("read_file", {"path": path, "start_line": max(1, start - 6),
                                             "end_line": (end or start) + 6})
    if "error" in result:
        raise HTTPException(404, result["error"])
    return {**result, "url": idx.source.blob_url(result["path"], start, end)}


@app.get("/api/repos", dependencies=[Depends(require_auth)])
def repos() -> list[dict[str, Any]]:
    from codeagent.index import list_indexes

    return list_indexes(get_settings())

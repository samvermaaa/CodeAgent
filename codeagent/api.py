"""
HTTP API (FastAPI). Stateless per request apart from an in-process index cache, so it runs the same
under uvicorn, Docker or a serverless function.

Callers may bring their own LLM key per request (headers X-LLM-Provider / X-LLM-Key / X-LLM-Model);
it is used for that request only and never stored or logged.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from collections import OrderedDict, defaultdict, deque
from typing import Any, Literal
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from codeagent import __version__
from codeagent.config import Settings, get_settings
from codeagent.index import RepoIndex, get_index, is_stale, prune
from codeagent.llm import LLMError, create_llm
from codeagent.sources import SourceError, describe

logger = logging.getLogger("codeagent.api")
app = FastAPI(title="CodeAgent API", version=__version__,
              description="Check what is said about a codebase against its code, ask cited questions, assess its health.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"],
                   allow_headers=["Authorization", "Content-Type", "X-LLM-Provider", "X-LLM-Key", "X-LLM-Model"])

_LOOPBACK = {"localhost", "127.0.0.1", "::1"}


@app.middleware("http")
async def _local_only(request: Request, call_next):
    """A server that can open local folders and has no password answers only this computer's own pages:
    otherwise any website the user visits could read their files through it."""
    s = get_settings()
    if s.allow_local_paths and not s.api_key:
        origin = request.headers.get("origin")
        hosts = [request.url.hostname] + ([urlparse(origin).hostname] if origin else [])
        if any(h not in _LOOPBACK for h in hosts):
            return JSONResponse({"detail": "This server can read local folders, so it only answers localhost. Set "
                                           "CODEAGENT_API_KEY, or ALLOW_LOCAL_PATHS=0 to serve git URLs only."}, 403)
    return await call_next(request)


# ------------------------------------------------------------------------------- shared state
_CACHE: OrderedDict[str, RepoIndex] = OrderedDict()
_RUNS: OrderedDict[str, _Run] = OrderedDict()  # streams that a page may rejoin after its connection dropped
_DONE: OrderedDict[tuple, tuple[float, list[dict]]] = OrderedDict()  # finished checks, to answer the same request again
_WARMING: list[str] = []  # evicted, but still being read into memory for a running request
_CACHE_MAX = 6
_LOCK = threading.Lock()
_BUILD_LOCKS = [threading.Lock() for _ in range(64)]  # shared by hash, so the list never grows
_HITS: defaultdict[str, deque] = defaultdict(deque)
REQUEST_BUDGET_S = 240
TRUST_PROXY = bool(os.environ.get("VERCEL") or os.environ.get("CODEAGENT_TRUST_PROXY"))
GRACE_S = 45.0  # how long a run goes on for a page that lost its connection
PING_S = 2.0  # a stream says something at least this often, or proxies and phones drop it as dead
VERIFY_BUDGET_S = 190  # hosted functions stop at 300 s
ASK_VERIFY_BUDGET_S = 150  # the agent itself needs part of that
RATE_LIMIT, RATE_WINDOW = 30, 600  # shortcut: per-process limiter; use Redis/Upstash when running many instances


def _build_lock(key: str) -> threading.Lock:
    return _BUILD_LOCKS[hash(key) % len(_BUILD_LOCKS)]


def _index(source: str, settings: Settings, refresh: bool = False) -> RepoIndex:
    try:
        key = describe(source, settings)[0]  # owner/repo, its URL and its URL with .git are one repo
        with _build_lock(key):  # concurrent requests for one repo build it once
            with _LOCK:
                cached = _CACHE.get(key)
                if cached is not None:
                    _CACHE.move_to_end(key)
            if cached is not None and not refresh and not is_stale(cached, settings):
                return cached
            if cached is not None and cached.source.url:
                cached.warm()  # its checkout is about to be replaced, and a request may still be reading it
            idx = get_index(source, settings, refresh=refresh)
            with _LOCK:
                _CACHE[key] = idx
                _CACHE.move_to_end(key)
                dropped = []
                most = min(_CACHE_MAX, settings.max_cached_repos or _CACHE_MAX)
                while len(_CACHE) > 1 and (len(_CACHE) > most or
                                           sum(i.stats.get("bytes", 0) for i in _CACHE.values()) > settings.max_total_bytes):
                    dropped.append(_CACHE.popitem(last=False))
                    _WARMING.append(dropped[-1][0])
    except SourceError as exc:
        raise HTTPException(400, str(exc)) from exc
    except OSError as exc:
        logger.exception("indexing failed")
        raise HTTPException(503, "The server could not store this repository; try again later") from exc
    if settings.max_cached_repos:
        for _, old in dropped:
            old.warm()  # a request may still be using it: from here on it reads from memory
    with _LOCK:
        for gone, _ in dropped:
            _WARMING.remove(gone)
    if settings.max_cached_repos:
        prune(settings, settings.max_cached_repos, _build_lock, lambda k: k in _CACHE or k in _WARMING)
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
    if (x_llm_provider or x_llm_model) and not x_llm_key and not s.api_key:  # the server's key buys only its own model
        raise HTTPException(400, "Choosing a provider or model needs your own key in X-LLM-Key")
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


# two callers who both send "1" would read each other's answers, so short ids are refused
Run = Field(default="", pattern=r"^$|^[\w-]{16,64}$",
            description="A random id of 16 to 64 characters. A new request with the same id rejoins that stream, from its start")


class AskRequest(BaseModel):
    source: str = Source
    question: str = Field(..., min_length=1, max_length=4000)
    history: list[Turn] = Field(default_factory=list, max_length=16)
    max_steps: int = Field(8, ge=1, le=12)
    verify: bool = Field(True, description="Check every statement against the code and correct wrong ones")
    run: str = Run


class VerifyRequest(BaseModel):
    source: str = Source
    text: str = Field(..., min_length=1, max_length=20_000, description="An AI answer, README section, PR text...")


class VerifyStreamRequest(VerifyRequest):
    skip: list[int] = Field(default=[], max_length=2_000, description="To carry on after a broken stream: ids already settled")
    run: str = Run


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

    llm = _llm(settings)  # first: its clock covers the indexing too
    idx = _index(body.source, get_settings())
    result = run(body.question, idx, llm, body.max_steps, [t.model_dump() for t in body.history],
                 verify=body.verify, verify_budget_s=ASK_VERIFY_BUDGET_S)
    return {"repo": idx.summary(), **result.to_dict()}


@app.post("/api/verify", dependencies=[Depends(require_auth), Depends(rate_limit)])
def verify(body: VerifyRequest, settings: Settings = Depends(llm_settings)) -> dict[str, Any]:
    """Check each statement in `text` against the code: supported, contradicted, miscited or unproven."""
    from codeagent.verify import Verifier

    llm = _llm(settings)
    return Verifier(_index(body.source, get_settings()), llm, budget_s=VERIFY_BUDGET_S).check(body.text).to_dict()


@app.post("/api/verify/stream", dependencies=[Depends(require_auth), Depends(rate_limit)])
def verify_stream(body: VerifyStreamRequest, settings: Settings = Depends(llm_settings)) -> StreamingResponse:
    """Server-sent events: repo, claims, verdict (a later one for the same id replaces it), report, done."""
    from codeagent.verify import Verifier

    llm = _llm(settings)

    def events():
        yield {"type": "status", "text": "Indexing repository…"}
        idx = _index(body.source, get_settings())
        yield {"type": "repo", "repo": idx.summary()}

        def check():
            for ev in Verifier(idx, llm, budget_s=VERIFY_BUDGET_S).stream(body.text, body.skip):
                yield {k: v for k, v in ev.items() if not k.startswith("_")}

        yield from _remembered(idx, settings, ("verify", body.text, *body.skip), check)
        yield {"type": "done"}

    return _stream(events, llm, body.run)


@app.post("/api/ask/stream", dependencies=[Depends(require_auth), Depends(rate_limit)])
def ask_stream(body: AskRequest, settings: Settings = Depends(llm_settings)) -> StreamingResponse:
    """Server-sent events: repo, tool_call, tool_result, thought, answer, claims, verdict, done (or error)."""
    from codeagent.agent import stream_agent

    llm = _llm(settings)  # fail fast with a normal HTTP error if no key

    def events():
        yield {"type": "status", "text": "Indexing repository…"}
        idx = _index(body.source, get_settings())
        yield {"type": "repo", "repo": idx.summary()}
        history = [t.model_dump() for t in body.history]
        yield from _remembered(idx, settings, ("ask", body.question, body.max_steps, body.verify, json.dumps(history)),
                               lambda: stream_agent(body.question, idx, llm, body.max_steps, history,
                                                    verify=body.verify, verify_budget_s=ASK_VERIFY_BUDGET_S))

    return _stream(events, llm, body.run)


def _remembered(idx: RepoIndex, settings: Settings, asked: tuple, work):
    """The events of `work()`, or those of an earlier run for the same request, commit and model, after a `remembered`
    event with its age. Kept only when every statement was settled, and never for a caller's own key.

    shortcut: per process, gone when the server restarts; use a shared store when that matters."""
    src = idx.source
    key = (src.name, src.commit, settings.llm_provider, settings.model, *asked)
    keep = bool(src.url and src.commit) and settings is get_settings()
    with _LOCK:
        hit = _DONE.get(key) if keep else None
        if hit:
            _DONE.move_to_end(key)
    if hit:
        yield {"type": "remembered", "age_s": round(time.time() - hit[0])}
        yield from hit[1]
        return
    events = []
    for ev in work():
        events.append(ev)
        yield ev
    last = events[-1] if events else {}
    claims = (last.get("report") or last.get("check") or {}).get("claims")
    if keep and claims and not any(c["unfinished"] or c["verdict"] == "unchecked" for c in claims):
        with _LOCK:
            _DONE[key] = (time.time(), events)
            while len(_DONE) > 128:
                _DONE.popitem(last=False)


class _Run:
    """One streamed answer. It outlives a dropped connection for a while, so that the page can come back for the rest."""

    def __init__(self) -> None:
        self.messages: list[str] = []
        self.over = False
        self.stop = threading.Event()  # nobody waits for it any more: no more model calls, and end at the next event
        self.readers: dict[object, tuple[asyncio.AbstractEventLoop, asyncio.Event]] = {}
        self.lock = threading.Lock()

    def put(self, message: str | None) -> None:
        with self.lock:
            if message is None:
                self.over = True
            else:
                self.messages.append(message)
            for loop, news in self.readers.values():
                try:
                    loop.call_soon_threadsafe(news.set)
                except RuntimeError:  # the server is shutting down: its event loop is closed
                    self.stop.set()

    def leave(self, reader: object, grace: float) -> None:
        with self.lock:
            self.readers.pop(reader, None)
            if self.readers or self.over:
                return
        if not grace:
            self.stop.set()
            return
        timer = threading.Timer(grace, self._stop_if_alone)
        timer.daemon = True
        timer.start()

    def _stop_if_alone(self) -> None:
        with self.lock:
            if not self.readers:
                self.stop.set()

    async def read(self, grace: float, resumed: bool):
        me, news, sent, t0 = object(), asyncio.Event(), 0, time.monotonic()
        with self.lock:
            self.readers[me] = (asyncio.get_running_loop(), news)
        try:
            if resumed:
                yield _sse({"type": "resumed"})
            while True:
                news.clear()
                over = self.over  # read before the messages: nothing is added after it
                while sent < len(self.messages):
                    sent += 1
                    yield self.messages[sent - 1]
                if over:
                    return
                try:
                    await asyncio.wait_for(news.wait(), PING_S)
                except asyncio.TimeoutError:
                    yield f": still working, {time.monotonic() - t0:.0f} s\n\n"
        finally:
            self.leave(me, grace)


def _join(run_id: str) -> tuple[_Run, bool]:
    """The run with this id and whether it was there already. Hosts may send a returning page to another machine,
    which does not know the run; the page then asks for what is left (`skip`)."""
    if not run_id:
        return _Run(), False
    with _LOCK:
        run = _RUNS.get(run_id)
        if run and not run.stop.is_set():
            return run, True
        run = _RUNS[run_id] = _Run()
        _RUNS.move_to_end(run_id)
        while len(_RUNS) > 64:
            _RUNS.popitem(last=False)
        return run, False


def _stream(events, llm=None, run_id: str = "") -> StreamingResponse:
    """Run a generator of events as SSE; a failure becomes an `error` event instead of a cut connection.

    The work runs in its own thread, so a comment line can go out while a model call takes its time."""
    run, resumed = _join(run_id)
    if llm is not None and not resumed:
        llm.stop = run.stop

    def messages():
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

    def work():
        t0, source = time.monotonic(), messages()
        try:
            for message in source:
                if run.stop.is_set():
                    break
                run.put(message)
        finally:
            run.put(None)
            source.close()
            logger.info("stream %s after %d events, %.1f s", "abandoned" if run.stop.is_set() else "done", len(run.messages),
                        time.monotonic() - t0)

    if resumed:
        logger.info("stream rejoined at %d events", len(run.messages))
    else:
        threading.Thread(target=work, daemon=True).start()
    return StreamingResponse(run.read(GRACE_S if run_id else 0, resumed), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _sse(event: dict) -> str:
    # plain ASCII: a broken character from a model cannot be encoded, and some readers split lines at U+2028
    return f"data: {json.dumps(event, default=str)}\n\n"


@app.post("/api/assess", dependencies=[Depends(require_auth)])
def assess_repo(body: AssessRequest, request: Request, settings: Settings = Depends(llm_settings)) -> Any:
    from codeagent import assess as A

    llm = None
    if body.summary:  # the only part that spends a model call
        rate_limit(request)
        llm = _llm(settings)

    idx = _index(body.source, get_settings())
    report = A.assess(idx, llm)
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

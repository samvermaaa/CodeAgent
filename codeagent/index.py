"""
Per-repo hybrid index: BM25 over code-aware tokens + optional dense embeddings, fused with RRF.

Stored under <cache>/indexes/<repo_id>/ as plain files (meta.json, chunks.jsonl, symbols.jsonl,
vectors.npy). Re-indexing re-embeds only chunks from files whose content hash changed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import threading
import time
from array import array
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from codeagent.chunking import Chunk, Symbol, chunk_file
from codeagent.config import Settings
from codeagent.embeddings import Embedder, get_embedder
from codeagent.profile import is_test_path
from codeagent.safety import looks_binary
from codeagent.sources import (
    Source,
    SourceError,
    _too_large,
    describe,
    drop_checkouts,
    list_files,
    make_repo_id,
    open_source,
    remove_tree,
)

INDEX_VERSION = 3
TEST_PRIOR = 0.6  # score multipliers for the source-first prior (see RepoIndex._prior)
DOC_PRIOR = 0.75
Progress = Callable[[str, int, int], None]

# ---------------------------------------------------------------------------------------- BM25
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_SUBWORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
STOPWORDS = frozenset(
    "the a an and or of to in on for is are was be by with as at it this that from how what where "
    "which who does do did can i we you use used using get set self return def function class "
    "import if else none true false null var let const new".split()
)


_SUFFIXES = (("ies", "i"), ("ied", "i"), ("ier", "i"), ("ing", ""), ("ers", ""), ("er", ""), ("ed", ""),
             ("es", ""), ("s", ""), ("y", "i"))


MAX_TEXT_CHARS = 48_000_000  # file text kept in memory per index; past this, files are read from disk


def _stem(tok: str) -> str:
    """Crude suffix stripper: classify/classified/classifier -> classifi. Good enough for BM25 recall."""
    for suf, rep in _SUFFIXES:
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            return tok[: -len(suf)] + rep
    return tok


def tokenize(text: str) -> list[str]:
    """Identifiers are kept whole *and* split: `getUserById` -> getuserbyid, get, user, by, id."""
    out: list[str] = []
    for word in _WORD.findall(text):
        out.extend(_word_tokens(word))
    return out


@lru_cache(maxsize=65_536)  # code repeats its words: a repo has far fewer distinct words than words
def _word_tokens(word: str) -> tuple[str, ...]:
    low = word.lower()
    parts = [p.lower() for p in _SUBWORD.findall(word)]
    out = [_stem(low)] if len(low) > 1 and low not in STOPWORDS else []
    if len(parts) > 1:
        out += [_stem(p) for p in parts if len(p) > 1 and p not in STOPWORDS]
    return tuple(out)


class BM25:
    """Postings in three flat arrays sorted by term, about 12 bytes per entry; Python tuples took ten times that."""

    def __init__(self, docs: Iterable[list[str]], k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.terms: dict[str, int] = {}
        lengths, terms, ids, tfs = array("I"), array("I"), array("I"), array("I")
        for i, doc in enumerate(docs):
            lengths.append(len(doc))
            counts = Counter(doc)
            terms.extend(self.terms.setdefault(t, len(self.terms)) for t in counts)
            ids.extend([i] * len(counts))
            tfs.extend(counts.values())
        self.n = len(lengths)
        self.doc_len = np.array(lengths, dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if self.n else 0.0
        by_term = np.asarray(terms, dtype=np.uint32)
        order = np.argsort(by_term, kind="stable")
        self.ids = np.asarray(ids, dtype=np.uint32)[order]
        self.tfs = np.asarray(tfs, dtype=np.float32)[order]
        self.starts = np.concatenate([[0], np.cumsum(np.bincount(by_term, minlength=len(self.terms)))])

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.n, dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / max(self.avgdl, 1e-9))
        for term in set(query_tokens):
            t = self.terms.get(term)
            if t is None:
                continue
            ids, tf = self.ids[self.starts[t]:self.starts[t + 1]], self.tfs[self.starts[t]:self.starts[t + 1]]
            idf = math.log(1 + (self.n - len(ids) + 0.5) / (len(ids) + 0.5))
            scores[ids] += idf * tf * (self.k1 + 1) / (tf + norm[ids])
        return scores


# --------------------------------------------------------------------------------------- index
@dataclass
class Hit:
    chunk: Chunk
    score: float
    ranks: dict[str, int] = field(default_factory=dict)

    def to_dict(self, max_lines: int | None = None) -> dict:
        text = self.chunk.text
        if max_lines is not None:
            lines = text.split("\n")
            text = "\n".join(lines[:max_lines]) + (f"\n… ({len(lines) - max_lines} more lines)" if len(lines) > max_lines else "")
        c = self.chunk
        return {"path": c.path, "start": c.start, "end": c.end, "symbol": c.symbol, "kind": c.kind,
                "lang": c.lang, "score": round(self.score, 4), "text": text}


@dataclass
class RepoIndex:
    source: Source
    files: dict[str, str]  # path -> sha1 of content
    chunks: list[Chunk]
    symbols: list[Symbol]
    vectors: np.ndarray | None = None
    embedder_name: str | None = None
    built_at: float = field(default_factory=time.time)
    stats: dict = field(default_factory=dict)
    signature: str = ""  # size and mtime of every file of a local folder, to notice edits
    _bm25: BM25 | None = field(default=None, repr=False)
    _embedder: Embedder | None = field(default=None, repr=False)
    _priors: dict | None = field(default=None, repr=False)

    @property
    def bm25(self) -> BM25:
        if self._bm25 is None:
            self._bm25 = BM25(tokenize(c.search_text()) for c in self.chunks)
        return self._bm25

    def attach_embedder(self, embedder: Embedder | None) -> None:
        if embedder is not None and embedder.name == self.embedder_name:
            self._embedder = embedder

    @property
    def modes(self) -> list[str]:
        return ["bm25", "dense", "hybrid"] if self.vectors is not None and self._embedder else ["bm25"]

    def _prior(self, query: str) -> np.ndarray:
        """Source-first prior: implementation beats tests and prose, unless the query asks for those."""
        if self._priors is None:
            self._priors = {
                "test": np.array([is_test_path(c.path) for c in self.chunks]),
                "doc": np.array([c.kind in ("doc", "text") for c in self.chunks]),
            }
        q = query.lower()
        prior = np.ones(len(self.chunks), dtype=np.float32)
        if not re.search(r"\b(tests?|spec|testing|fixtures?)\b", q):
            prior[self._priors["test"]] *= TEST_PRIOR
        if not re.search(r"\b(readme|docs?|documentation|guide|changelog|explain the project)\b", q):
            prior[self._priors["doc"]] *= DOC_PRIOR
        return prior

    def search(self, query: str, k: int = 8, mode: str = "auto", path_prefix: str | None = None,
               prefer_source: bool = True) -> list[Hit]:
        if not self.chunks:
            return []
        if mode == "auto":
            mode = "hybrid" if "hybrid" in self.modes else "bm25"
        if mode != "bm25" and mode not in self.modes:
            raise ValueError(f"mode {mode!r} needs an index built with embeddings (have: {self.modes})")
        mask = None
        if path_prefix:
            prefix = path_prefix.strip("/")
            mask = np.array([c.path.startswith(prefix) for c in self.chunks])
        rankings: dict[str, np.ndarray] = {}
        raw: dict[str, np.ndarray] = {}
        if mode in ("bm25", "hybrid"):
            raw["bm25"] = self.bm25.scores(tokenize(query))
        if mode in ("dense", "hybrid"):
            q = self._embedder.embed([query], is_query=True)[0]
            raw["dense"] = self.vectors.astype(np.float32) @ q
        pool = max(k * 6, 50)
        prior = self._prior(query) if prefer_source else None
        for name, scores in raw.items():
            s = scores.copy()
            if name == "bm25":
                s[s <= 0] = -np.inf  # no lexical overlap: not a BM25 candidate
            if prior is not None:
                s = np.where(s > 0, s * prior, s / np.maximum(prior, 1e-6))
            if mask is not None:
                s[~mask] = -np.inf
            order = np.argsort(-s)[:pool]
            rankings[name] = order[np.isfinite(s[order])]
        if mode != "hybrid":
            name = mode
            order = rankings[name][:k]
            return [Hit(self.chunks[i], float(raw[name][i]), {name: r + 1}) for r, i in enumerate(order)]
        fused: dict[int, float] = defaultdict(float)
        ranks: dict[int, dict[str, int]] = defaultdict(dict)
        for name, order in rankings.items():
            for r, i in enumerate(order):
                fused[int(i)] += 1.0 / (60 + r + 1)  # reciprocal rank fusion
                ranks[int(i)][name] = r + 1
        best = sorted(fused, key=fused.__getitem__, reverse=True)[:k]
        return [Hit(self.chunks[i], fused[i], ranks[i]) for i in best]

    def read(self, path: str) -> str | None:
        """Text of an indexed file (only indexed files are readable through tools)."""
        texts = self.__dict__.setdefault("_texts", {})  # opening files again and again was 94% of a claim check
        if path in texts:
            return texts[path]
        if path not in self.files:
            return None
        try:
            text = (self.source.root / path).read_bytes().decode("utf-8", errors="replace")
        except OSError:  # deleted or locked since it was indexed
            return None
        self._text_chars = self.__dict__.get("_text_chars", 0) + len(text)
        if self._text_chars <= MAX_TEXT_CHARS:
            texts[path] = text
        return text

    def warm(self) -> None:
        """Read every file into memory in parallel, for work that is about to look at all of them."""
        with ThreadPoolExecutor(max_workers=16) as pool:
            for _ in pool.map(self.read, list(self.files)):
                pass

    def summary(self) -> dict:
        return {"repo_id": self.source.repo_id, "name": self.source.name, "spec": self.source.spec,
                "commit": self.source.commit, "url": self.source.url, "built_at": self.built_at,
                "embedder": self.embedder_name, "modes": self.modes, **self.stats}


# ---------------------------------------------------------------------------------- persistence
def index_dir(settings: Settings, repo_id: str) -> Path:
    return settings.cache_dir / "indexes" / repo_id


def save_index(idx: RepoIndex, settings: Settings) -> Path:
    d = index_dir(settings, idx.source.repo_id)
    tmp = d.with_name(f"{d.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    s = idx.source
    meta = {"version": INDEX_VERSION, "source": {"spec": s.spec, "name": s.name, "root": str(s.root),
            "commit": s.commit, "url": s.url}, "files": idx.files, "embedder": idx.embedder_name,
            "built_at": idx.built_at, "stats": idx.stats, "signature": idx.signature}
    (tmp / "meta.json").write_text(json.dumps(meta))
    with (tmp / "chunks.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(c.to_dict()) + "\n" for c in idx.chunks)
    with (tmp / "symbols.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(s.to_dict()) + "\n" for s in idx.symbols)
    if idx.vectors is not None:
        np.save(tmp / "vectors.npy", idx.vectors.astype(np.float16))
    shutil.rmtree(d, ignore_errors=True)
    try:
        tmp.rename(d)
    except OSError:  # another process saved the same index first: its copy is as good as ours
        shutil.rmtree(tmp, ignore_errors=True)
    return d


def load_index(settings: Settings, repo_id: str) -> RepoIndex | None:
    d = index_dir(settings, repo_id)
    try:
        meta = json.loads((d / "meta.json").read_text())
    except (OSError, ValueError):
        return None
    if meta.get("version") != INDEX_VERSION:
        return None
    src = meta["source"]
    source = Source(spec=src["spec"], name=src["name"], root=Path(src["root"]), commit=src["commit"], url=src["url"])
    if not source.root.exists():  # e.g. serverless /tmp was recycled
        return None
    try:
        with (d / "chunks.jsonl").open(encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f]
        with (d / "symbols.jsonl").open(encoding="utf-8") as f:
            symbols = [Symbol(**json.loads(line)) for line in f]
        vec_path = d / "vectors.npy"
        vectors = np.load(vec_path) if vec_path.exists() else None
    except (OSError, ValueError, TypeError):  # half-written or being replaced: rebuild
        return None
    return RepoIndex(source, meta["files"], chunks, symbols, vectors, meta["embedder"], meta["built_at"], meta["stats"],
                     meta.get("signature", ""))


def list_indexes(settings: Settings) -> list[dict]:
    root = settings.cache_dir / "indexes"
    out = []
    for d in sorted(root.glob("*")) if root.exists() else []:
        if d.name.endswith(".tmp"):
            continue
        try:
            meta = json.loads((d / "meta.json").read_text())
        except (OSError, ValueError):
            continue
        if not settings.allow_local_paths and not meta["source"]["url"]:
            continue
        out.append({"repo_id": d.name, "name": meta["source"]["name"], "spec": meta["source"]["spec"],
                    "commit": meta["source"]["commit"], "embedder": meta["embedder"], **meta["stats"]})
    return out


def prune(settings: Settings, keep: int, lock: Callable[[str], threading.Lock], in_use: Callable[[str], bool]) -> None:
    """Delete the oldest fetched repos (checkout and index) beyond `keep`. Skips whatever is being used or built."""
    metas = []
    for d in (settings.cache_dir / "indexes").glob("*"):
        try:
            meta = json.loads((d / "meta.json").read_text())
        except (OSError, ValueError):
            continue
        if meta["source"]["url"]:
            metas.append((meta["built_at"], meta["source"]["spec"], Path(meta["source"]["root"]), d))
    for _, spec, root, d in sorted(metas, key=lambda m: m[0], reverse=True)[keep:]:
        held = lock(spec)
        if held.acquire(blocking=False):
            try:
                if not in_use(spec):
                    remove_tree(d)
                    remove_tree(root)
                    drop_checkouts(spec, settings)
            finally:
                held.release()


def delete_index(settings: Settings, repo_id: str) -> bool:
    d = index_dir(settings, repo_id)
    if repo_id in ("", ".", "..") or d.parent != settings.cache_dir / "indexes" or not d.exists():
        return False  # an id is a folder name, never a path
    shutil.rmtree(d)
    return True


# ------------------------------------------------------------------------------------- building
def build_index(source: Source, settings: Settings, embedder: Embedder | None = None,
                previous: RepoIndex | None = None, progress: Progress | None = None) -> RepoIndex:
    t0 = time.perf_counter()
    paths = list_files(source, settings)
    signature = _signature(source, paths)  # taken first: an edit during the build makes the index stale, not wrong
    files: dict[str, str] = {}
    chunks: list[Chunk] = []
    symbols: list[Symbol] = []
    langs: Counter[str] = Counter()
    loc = size = 0
    for n, (rel, data) in enumerate(_read_all(source.root, paths)):
        if progress and n % 50 == 0:
            progress("chunking", n, len(paths))
        if data is None and source.url and not (source.root / rel).exists() and not (source.root / rel).is_symlink():
            raise SourceError(f"The copy of {source.name} disappeared while it was being read. Try again")
        if data is None or looks_binary(data):
            continue
        size += len(data)
        if size > settings.max_total_bytes:
            raise SourceError(_too_large(settings))
        files[rel] = hashlib.sha1(data).hexdigest()
        text = data.decode("utf-8", errors="replace")
        c, s = chunk_file(rel, text, settings.chunk_lines, settings.chunk_overlap)
        chunks.extend(c)
        symbols.extend(s)
        n_lines = text.count("\n") + 1
        loc += n_lines
        if c:
            langs[c[0].lang] += n_lines

    vectors = None
    if embedder is not None and chunks:
        vectors = _embed_incremental(chunks, files, embedder, previous, progress)
    stats = {"files": len(files), "chunks": len(chunks), "symbols": len(symbols), "lines": loc, "bytes": size,
             "languages": dict(langs.most_common()), "index_seconds": round(time.perf_counter() - t0, 2)}
    idx = RepoIndex(source, files, chunks, symbols, vectors, embedder.name if vectors is not None else None,
                    stats=stats, signature=signature)
    idx.attach_embedder(embedder)
    return idx


def _read_all(root: Path, paths: list[str]) -> Iterator[tuple[str, bytes | None]]:
    """Contents of the files, read in parallel: opening them one by one was half of the build time."""
    def read(rel: str) -> bytes | None:
        try:
            return (root / rel).read_bytes()
        except OSError:
            return None

    with ThreadPoolExecutor(max_workers=16) as pool:
        for i in range(0, len(paths), 200):  # in slices, so a big repo is never in memory twice
            part = paths[i:i + 200]
            yield from zip(part, pool.map(read, part))


def _embed_incremental(chunks, files, embedder, previous, progress) -> np.ndarray:
    reuse: dict[tuple, np.ndarray] = {}
    if previous is not None and previous.vectors is not None and previous.embedder_name == embedder.name:
        for c, v in zip(previous.chunks, previous.vectors):
            if previous.files.get(c.path) == files.get(c.path):
                reuse[(c.path, c.start, c.end)] = v
    todo = [i for i, c in enumerate(chunks) if (c.path, c.start, c.end) not in reuse]
    out = np.zeros((len(chunks), embedder.dim), dtype=np.float32)
    for i, c in enumerate(chunks):
        v = reuse.get((c.path, c.start, c.end))
        if v is not None:
            out[i] = v
    batch = 64
    for b in range(0, len(todo), batch):
        if progress:
            progress("embedding", b, len(todo))
        ids = todo[b : b + batch]
        out[ids] = embedder.embed([chunks[i].search_text() for i in ids], is_query=False)
    return out


_BUILDING: dict[str, threading.Lock] = {}
CHECKOUT_GRACE_S = 3600  # another process may still be reading a checkout this young


def get_index(spec: str, settings: Settings, refresh: bool = False, progress: Progress | None = None,
              embedder: Embedder | None | str = "default") -> RepoIndex:
    """Load the index for a source spec, building (or incrementally refreshing) it when needed."""
    norm, name = describe(spec, settings)
    repo_id = make_repo_id(name, norm)
    if embedder == "default":
        try:
            embedder = get_embedder(settings)
        except (ValueError, ImportError, OSError) as exc:
            raise SourceError(f"The embedder could not be loaded: {exc}") from exc
    with _BUILDING.setdefault(f"{settings.cache_dir}|{repo_id}", threading.Lock()):  # the second caller gets the first one's index
        return _get_index(spec, norm, name, repo_id, settings, refresh, progress, embedder)


def _get_index(spec: str, norm: str, name: str, repo_id: str, settings: Settings, refresh: bool, progress: Progress | None,
               embedder: Embedder | None) -> RepoIndex:
    existing = load_index(settings, repo_id)
    if existing is not None and not refresh:
        embedded = embedder is None or existing.embedder_name == embedder.name or not existing.chunks
        if embedded and not is_stale(existing, settings):
            existing.attach_embedder(embedder)
            return existing
    source = open_source(spec, settings, refresh=refresh)
    try:
        idx = build_index(source, settings, embedder, existing, progress)
        if not idx.files:
            raise SourceError(f"{name} has no text files to index")
        save_index(idx, settings)
    except BaseException:  # refused or failed: leave nothing behind, and the old copy as it was
        if source.url and not (existing and existing.source.root == source.root):
            remove_tree(source.root)
        raise
    if source.url:  # the previous checkout stays too: someone may hold the index that reads it
        drop_checkouts(norm, settings, [source.root, *([existing.source.root] if existing else [])], CHECKOUT_GRACE_S)
    return idx


def _signature(source: Source, paths: list[str]) -> str:
    if source.url is not None:  # a fetched commit does not change
        return ""
    h = hashlib.sha1()
    for p in paths:
        try:
            st = (source.root / p).stat()
        except OSError:
            continue
        h.update(f"{p}\0{st.st_size}\0{st.st_mtime_ns}\n".encode("utf-8", "surrogateescape"))
    return h.hexdigest()


def is_stale(idx: RepoIndex, settings: Settings) -> bool:
    """True when files in a local folder changed since it was indexed, committed or not."""
    if idx.source.url is not None:
        return False
    return (_head(idx.source) not in (None, idx.source.commit)
            or _signature(idx.source, list_files(idx.source, settings)) != idx.signature)


def _head(source: Source) -> str | None:
    git_head = source.root / ".git" / "HEAD"
    if not git_head.exists():
        return None
    try:
        from codeagent.sources import _git

        return _git("rev-parse", "HEAD", cwd=source.root)
    except Exception:  # noqa: BLE001 - staleness check is best-effort
        return None

"""Shared helpers for the eval scripts: datasets, pinned checkouts, metrics."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
REPOS_DIR = EVAL_DIR / ".repos"
RESULTS_DIR = EVAL_DIR / "results"


def load_datasets(names: list[str] | None = None) -> list[dict]:
    out = []
    for p in sorted((EVAL_DIR / "datasets").glob("*.json")):
        if p.stem.startswith("claims-"):  # statements for eval.claims, not questions
            continue
        if names and p.stem not in names:
            continue
        ds = json.loads(p.read_text(encoding="utf-8"))
        ds["name"] = p.stem
        out.append(ds)
    return out


def checkout(ds: dict) -> Path:
    """Shallow-fetch the dataset's repo at its pinned commit into eval/.repos/<name>."""
    dest = REPOS_DIR / ds["name"]
    if dest.exists():
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=dest, capture_output=True, text=True).stdout.strip()
        if head == ds["commit"]:
            return dest
        subprocess.run(["git", "fetch", "-q", "--depth", "1", "origin", ds["commit"]], cwd=dest, check=True)
        subprocess.run(["git", "checkout", "-q", ds["commit"]], cwd=dest, check=True)
        return dest
    dest.mkdir(parents=True)
    for args in (["init", "-q"], ["remote", "add", "origin", ds["repo"]],
                 ["fetch", "-q", "--depth", "1", "origin", ds["commit"]], ["checkout", "-q", "FETCH_HEAD"]):
        subprocess.run(["git", *args], cwd=dest, check=True)
    return dest


def file_ranking(paths: list[str]) -> list[str]:
    """Chunk-level ranking -> file-level ranking (first occurrence wins)."""
    seen: list[str] = []
    for p in paths:
        if p not in seen:
            seen.append(p)
    return seen


def score(ranked_files: list[str], gold: list[str]) -> dict[str, float]:
    gold_set = set(gold)
    first = next((i for i, p in enumerate(ranked_files[:10]) if p in gold_set), None)
    return {
        "hit@1": float(first is not None and first < 1),
        "hit@5": float(first is not None and first < 5),
        "hit@10": float(first is not None),
        "mrr@10": 0.0 if first is None else 1.0 / (first + 1),
    }


def mean(rows: list[dict[str, float]], key: str) -> float:
    return sum(r[key] for r in rows) / len(rows) if rows else 0.0


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]

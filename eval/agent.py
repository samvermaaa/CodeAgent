"""
End-to-end agent benchmark on the same labelled questions (needs an LLM key).

    python -m eval.agent --datasets ky cobra founderos --embedder none
    python -m eval.agent --api https://codeagent-self.vercel.app   # the deployed server, its own model and key

Per question: does the answer cite a gold file (answer file-recall), are its citations real
(`path:start-end` exists) and grounded (the agent actually saw those lines), plus latency, tool
rounds, LLM calls and tokens. Writes eval/results/agent.json and eval/results/agent.md.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from codeagent.agent import ask
from codeagent.config import get_settings
from codeagent.embeddings import get_embedder
from codeagent.index import build_index
from codeagent.llm import LLMError, create_llm
from codeagent.sources import open_source
from eval.common import RESULTS_DIR, checkout, load_datasets, pct


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--embedder", default="none", help="none (BM25, the hosted config) | local (MiniLM hybrid)")
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--pause", type=float, default=2.0, help="seconds between questions (rate limits)")
    ap.add_argument("--api", help="ask a running CodeAgent server (its /api/ask) instead of a local LLM")
    args = ap.parse_args()
    if args.api:
        return run_api(args)

    settings = replace(get_settings(), cache_dir=Path(__file__).parent / ".cache", embedder=args.embedder,
                       embedding_model="")
    llm = create_llm(settings)
    emb = get_embedder(settings)
    rows = []
    for ds in load_datasets(args.datasets):
        idx = build_index(open_source(str(checkout(ds)), settings), settings, emb)
        for item in ds["questions"]:
            t0 = time.perf_counter()
            try:
                r = ask(item["q"], idx, llm, max_steps=args.max_steps)
            except LLMError as exc:
                rows.append({"dataset": ds["name"], "q": item["q"], "error": str(exc)[:200],
                             "latency_ms": (time.perf_counter() - t0) * 1000})
                print(f"[{ds['name']}] ERROR {item['q'][:50]}: {exc}", flush=True)
                continue
            rows.append(_row(ds, item, r))
            time.sleep(args.pause)

    write_results(rows, f"{llm.provider}:{llm.model}", emb.name if emb else "none (BM25)", args.max_steps)


def _post(url: str, body: dict, timeout: float = 330) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    for _ in range(12):  # the server allows 30 questions per 10 minutes: wait out a 429 instead of failing
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - URL comes from the CLI
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            if exc.code != 429:
                raise
            time.sleep(60)
    raise TimeoutError("still rate limited after 12 minutes")


def run_api(args) -> None:
    """Same questions against a deployed server: the repo is fetched there at the pinned commit."""
    base = args.api.rstrip("/")
    with urllib.request.urlopen(f"{base}/api/health", timeout=30) as resp:  # noqa: S310
        llm = json.loads(resp.read())["llm"]
    rows = []
    for ds in load_datasets(args.datasets):
        source = f"{ds['repo']}@{ds['commit']}"
        for item in ds["questions"]:
            t0 = time.perf_counter()
            try:
                data = _post(f"{base}/api/ask", {"source": source, "question": item["q"], "max_steps": args.max_steps})
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                detail = exc.read().decode(errors="replace")[:200] if isinstance(exc, urllib.error.HTTPError) else ""
                rows.append({"dataset": ds["name"], "q": item["q"], "error": f"{exc} {detail}".strip()[:200],
                             "latency_ms": (time.perf_counter() - t0) * 1000})
                print(f"[{ds['name']}] ERROR {item['q'][:50]}: {exc} {detail[:120]}", flush=True)
                time.sleep(args.pause)
                continue
            r = SimpleNamespace(**{k: data[k] for k in ("answer", "citations", "tool_calls", "steps", "llm_calls",
                                                         "usage", "latency_ms")})
            rows.append(_row(ds, item, r))
            time.sleep(args.pause)
    write_results(rows, f"{llm['provider']}:{llm['model']} via {base}", "none (BM25)", args.max_steps)


def _row(ds: dict, item: dict, r) -> dict:
    cites = r.citations
    cited_files = {c["path"] for c in cites if c["valid"]}
    row = {"dataset": ds["name"], "q": item["q"], "gold": item["gold"],
           "gold_cited": bool(cited_files & set(item["gold"])), "citations": len(cites),
           "valid": sum(c["valid"] for c in cites), "grounded": sum(c["grounded"] for c in cites),
           "steps": r.steps, "llm_calls": r.llm_calls, "input_tokens": r.usage["input_tokens"],
           "output_tokens": r.usage["output_tokens"], "latency_ms": r.latency_ms,
           "tools": [t["name"] for t in r.tool_calls], "answer": r.answer}
    print(f"[{ds['name']}] gold_cited={row['gold_cited']} cites={row['valid']}/{row['citations']} "
          f"grounded={row['grounded']} steps={r.steps} {r.latency_ms / 1000:.1f}s  {item['q'][:60]}", flush=True)
    return row


def write_results(rows: list[dict], model: str, embedder: str, max_steps: int) -> None:
    ok = [r for r in rows if "error" not in r]
    total_c = sum(r["citations"] for r in ok)
    lat = [r["latency_ms"] for r in ok]
    summary = {
        "model": model, "embedder": embedder,
        "questions": len(rows), "errors": len(rows) - len(ok),
        "answer_file_recall": round(sum(r["gold_cited"] for r in ok) / max(len(ok), 1), 3),
        "answers_with_citations": round(sum(r["citations"] > 0 for r in ok) / max(len(ok), 1), 3),
        "citation_validity": round(sum(r["valid"] for r in ok) / max(total_c, 1), 3),
        "citation_grounding": round(sum(r["grounded"] for r in ok) / max(total_c, 1), 3),
        "avg_tool_rounds": round(sum(r["steps"] for r in ok) / max(len(ok), 1), 2),
        "avg_llm_calls": round(sum(r["llm_calls"] for r in ok) / max(len(ok), 1), 2),
        "avg_input_tokens": round(sum(r["input_tokens"] for r in ok) / max(len(ok), 1)),
        "avg_output_tokens": round(sum(r["output_tokens"] for r in ok) / max(len(ok), 1)),
        "latency_p50_s": round(pct(lat, 50) / 1000, 2), "latency_p95_s": round(pct(lat, 95) / 1000, 2),
        "date": time.strftime("%Y-%m-%d"),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "agent.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    md = ["# Agent benchmark", "", f"{summary['questions']} questions · model `{summary['model']}` · retrieval "
          f"`{summary['embedder']}` · max {max_steps} tool rounds · {summary['date']}", "",
          "| Metric | Value |", "|---|---|"]
    labels = {
        "answer_file_recall": "Answer cites a gold file", "answers_with_citations": "Answers with ≥1 citation",
        "citation_validity": "Citations that exist (file + line range)",
        "citation_grounding": "Citations grounded in lines the agent read", "avg_tool_rounds": "Avg tool rounds",
        "avg_llm_calls": "Avg LLM calls", "avg_input_tokens": "Avg input tokens", "avg_output_tokens": "Avg output tokens",
        "latency_p50_s": "Latency p50 (s)", "latency_p95_s": "Latency p95 (s)", "errors": "Errors",
    }
    md += [f"| {label} | {summary[k]} |" for k, label in labels.items()]
    md += ["", "Reproduce: `python -m eval.agent`."]
    (RESULTS_DIR / "agent.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

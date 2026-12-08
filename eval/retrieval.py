"""
Retrieval benchmark: does the right *file* come back for a natural-language question?

    python -m eval.retrieval                       # all datasets, all configs
    python -m eval.retrieval --datasets ky --configs bm25 hybrid-bge

Metrics are file-level: Hit@k (a gold file is in the top k distinct files) and MRR@10.
Writes eval/results/retrieval.json and eval/results/retrieval.md.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import replace
from pathlib import Path

from codeagent.config import Settings
from codeagent.embeddings import LocalEmbedder
from codeagent.index import build_index
from codeagent.sources import open_source
from eval.common import RESULTS_DIR, checkout, file_ranking, load_datasets, mean, score

CONFIGS = {
    # name: (embedding model or None, search mode, source-first prior)
    "v1-baseline": ("v1", None, False),
    "bm25-no-prior": (None, "bm25", False),
    "bm25": (None, "bm25", True),
    "dense-minilm": ("sentence-transformers/all-MiniLM-L6-v2", "dense", True),
    "dense-bge": ("BAAI/bge-small-en-v1.5", "dense", True),
    "hybrid-bge-no-prior": ("BAAI/bge-small-en-v1.5", "hybrid", False),
    "hybrid-minilm": ("sentence-transformers/all-MiniLM-L6-v2", "hybrid", True),
    "hybrid-bge": ("BAAI/bge-small-en-v1.5", "hybrid", True),
}


def run(dataset_names: list[str] | None, config_names: list[str]) -> dict:
    settings = replace(Settings(), cache_dir=Path(__file__).parent / ".cache")
    embedders: dict[str, LocalEmbedder] = {}
    results: dict = {"configs": {}, "datasets": {}, "machine": platform.platform(), "date": time.strftime("%Y-%m-%d")}
    for ds in load_datasets(dataset_names):
        root = checkout(ds)
        source = open_source(str(root), settings)
        results["datasets"][ds["name"]] = {"repo": ds["repo"], "commit": ds["commit"], "language": ds["language"],
                                           "questions": len(ds["questions"])}
        indexes: dict[str, object] = {}
        for cfg in config_names:
            model, mode, prior = CONFIGS[cfg]
            t0 = time.perf_counter()
            if model == "v1":
                from eval.v1_baseline import V1Retriever

                retriever = V1Retriever(root)
                build_s = time.perf_counter() - t0

                def search(q: str, _r=retriever) -> list[str]:
                    return _r.search(q, k=10)
            else:
                key = model or "none"
                if key not in indexes:
                    emb = None
                    if model:
                        emb = embedders.setdefault(model, LocalEmbedder(model))
                    indexes[key] = build_index(source, settings, emb)
                    _ = indexes[key].bm25  # build lazily-created BM25 inside the timed section
                idx = indexes[key]
                build_s = time.perf_counter() - t0

                def search(q: str, _i=idx, _m=mode, _p=prior) -> list[str]:
                    return [h.chunk.path for h in _i.search(q, k=40, mode=_m, prefer_source=_p)]

            rows, latencies = [], []
            for item in ds["questions"]:
                t = time.perf_counter()
                ranked = file_ranking(search(item["q"]))
                latencies.append((time.perf_counter() - t) * 1000)
                rows.append({"q": item["q"], "gold": item["gold"], "top5": ranked[:5], **score(ranked, item["gold"])})
            summary = {m: round(mean(rows, m), 3) for m in ("hit@1", "hit@5", "hit@10", "mrr@10")}
            summary["query_ms"] = round(sum(latencies) / len(latencies), 1)
            summary["index_s"] = round(build_s, 1)
            results["configs"].setdefault(cfg, {})[ds["name"]] = {**summary, "rows": rows}
            print(f"{ds['name']:>10} {cfg:<14} " + "  ".join(f"{k}={v}" for k, v in summary.items()), flush=True)
    for per_ds in results["configs"].values():
        allrows = [r for d in per_ds.values() for r in d["rows"]]
        per_ds["_overall"] = {m: round(mean(allrows, m), 3) for m in ("hit@1", "hit@5", "hit@10", "mrr@10")}
    return results


def to_markdown(res: dict) -> str:
    names = list(res["datasets"])
    total_q = sum(d["questions"] for d in res["datasets"].values())
    lines = [f"# Retrieval benchmark ({res['date']})", "",
             f"{total_q} hand-labelled questions over {len(names)} repos. File-level metrics: Hit@k = a gold file "
             "is among the top k distinct files returned; MRR@10 = mean reciprocal rank of the first gold file.", "",
             "| Repo | Language | Commit | Questions |", "|---|---|---|---|"]
    lines += [f"| {d['repo'].removeprefix('https://github.com/')} | {d['language']} | `{d['commit'][:10]}` | {d['questions']} |"
              for d in res["datasets"].values()]
    lines += ["", "## Overall", "", "| Config | Hit@1 | Hit@5 | Hit@10 | MRR@10 |", "|---|---|---|---|---|"]
    for cfg, per in res["configs"].items():
        o = per["_overall"]
        lines.append(f"| {cfg} | {o['hit@1']:.2f} | {o['hit@5']:.2f} | {o['hit@10']:.2f} | {o['mrr@10']:.2f} |")
    lines += ["", "## Per repo (Hit@5 / MRR@10, avg query ms)", "", "| Config | " + " | ".join(names) + " |",
              "|---|" + "---|" * len(names)]
    for cfg, per in res["configs"].items():
        cells = [f"{per[n]['hit@5']:.2f} / {per[n]['mrr@10']:.2f} ({per[n]['query_ms']} ms)" if n in per else "-"
                 for n in names]
        lines.append(f"| {cfg} | " + " | ".join(cells) + " |")
    lines += ["", f"Machine: {res['machine']} (CPU). Reproduce: `python -m eval.retrieval`."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    args = ap.parse_args()
    res = run(args.datasets, args.configs)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "retrieval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (RESULTS_DIR / "retrieval.md").write_text(to_markdown(res), encoding="utf-8")
    print(to_markdown(res))


if __name__ == "__main__":
    main()

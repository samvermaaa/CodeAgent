"""
Can the checker tell true statements about a codebase from false ones?

120 hand-labelled statements (60 true, 60 false in one checkable way) over three pinned repos. FounderOS was
used while building the checker; cobra and ky were held out.

    python -m eval.claims                          # judge with the configured model
    python -m eval.claims --api https://host       # judge through a deployed server
    python -m eval.claims --api ... --resume       # carry on after a run that broke off
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import urllib.error
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from codeagent.config import get_settings
from codeagent.index import build_index
from codeagent.llm import LLMError, create_llm
from codeagent.sources import open_source
from codeagent.verify import Verifier
from eval.agent import _post
from eval.common import EVAL_DIR, RESULTS_DIR, checkout, load_datasets

DEV = "founderos"
NO_ANSWER = re.compile(r"call failed|is busy|time limit")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--api")
    ap.add_argument("--provider")
    ap.add_argument("--model")
    ap.add_argument("--no-second-look", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="claims")
    ap.add_argument("--resume", action="store_true", help="keep the rows of a run that broke off")
    args = ap.parse_args()
    settings = get_settings()
    if args.provider or args.model:
        settings = replace(settings, llm_provider=args.provider or settings.llm_provider, llm_model=args.model or "")
    rows, model, lost = [], "", []
    partial = RESULTS_DIR / f"_{args.out}.partial.jsonl"
    RESULTS_DIR.mkdir(exist_ok=True)
    kept = [json.loads(x) for x in partial.read_text(encoding="utf-8").splitlines()] if args.resume and partial.exists() else []
    done = {r["id"]: r for r in kept if not (r["verdict"] == "unchecked" and NO_ANSWER.search(r["reason"]))}
    if not args.resume:
        partial.unlink(missing_ok=True)
    lock = threading.Lock()
    for ds in load_datasets(args.datasets):
        claims = json.loads((EVAL_DIR / "datasets" / f"claims-{ds['name']}.json").read_text(encoding="utf-8"))["claims"]
        idx = None if args.api else build_index(open_source(str(checkout(ds)), settings), settings)

        def one(item, ds=ds, idx=idx):
            if item["id"] in done:
                return done[item["id"]]
            t0 = time.perf_counter()
            if args.api:
                rep = _post(f"{args.api.rstrip('/')}/api/verify", {"source": f"{ds['repo']}@{ds['commit']}", "text": item["text"]})
            else:
                rep = Verifier(idx, create_llm(settings), not args.no_second_look).check(item["text"]).to_dict()
            got = rep["claims"]
            order = ["contradicted", "unproven", "unchecked", "miscited", "supported"]
            top = min(got, key=lambda c: order.index(c["verdict"])) if got else {"verdict": "unchecked", "reason": "no claim found"}
            row = {"id": item["id"], "dataset": ds["name"], "kind": item["kind"], "label": item["label"] in (True, "true"),
                   "verdict": top["verdict"], "text": item["text"], "reason": top.get("reason", ""), "quote": top.get("quote", ""),
                   "why": item["why"], "seconds": round(time.perf_counter() - t0, 1), "model": rep["model"],
                   "tokens": rep["usage"]["input_tokens"] + rep["usage"]["output_tokens"]}
            if row["verdict"] == "unchecked" and NO_ANSWER.search(row["reason"]):  # the model service refused: no verdict yet
                raise LLMError(row["reason"])
            good = row["verdict"] in ("supported", "miscited") if row["label"] else row["verdict"] == "contradicted"
            print(f"{'ok  ' if good else 'MISS'} {row['id']:14} {str(row['label']):5} -> {row['verdict']:12} {row['seconds']}s", flush=True)
            with lock, partial.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            return row

        def careful(item, one=one):
            try:
                return one(item)
            except (OSError, LLMError) as exc:  # urllib's errors are OSErrors
                body = exc.read()[:300] if isinstance(exc, urllib.error.HTTPError) else ""
                print(f"LOST {item['id']:14} {exc} {body}", flush=True)
                lost.append(item["id"])

        with ThreadPoolExecutor(args.workers) as pool:
            rows += [r for r in pool.map(careful, claims) if r]
    if lost:  # never publish a score that quietly leaves statements out
        sys.exit(f"{len(lost)} statements got no answer: {', '.join(lost)}. Run again with --resume.")
    model = rows[-1]["model"] or model
    write(rows, model + (f" via {args.api}" if args.api else ""), args.out)


def metrics(rows: list[dict]) -> dict:
    judged = [r for r in rows if r["verdict"] != "unchecked"]
    false = [r for r in judged if not r["label"]]
    true = [r for r in judged if r["label"]]
    flagged = [r for r in judged if r["verdict"] == "contradicted"]
    n = lambda a, b: round(a / b, 3) if b else None  # noqa: E731
    return {
        "claims": len(rows), "judged": len(judged),
        "false_caught": n(sum(r["verdict"] == "contradicted" for r in false), len(false)),
        "false_passed": n(sum(r["verdict"] in ("supported", "miscited") for r in false), len(false)),
        "true_confirmed": n(sum(r["verdict"] in ("supported", "miscited") for r in true), len(true)),
        "true_flagged": n(sum(r["verdict"] == "contradicted" for r in true), len(true)),
        "flag_precision": n(sum(not r["label"] for r in flagged), len(flagged)),
    }


def write(rows: list[dict], model: str, name: str) -> None:
    groups = {"held out (cobra, ky)": [r for r in rows if r["dataset"] != DEV],
              "development (FounderOS)": [r for r in rows if r["dataset"] == DEV], "all": rows}
    summary = {k: metrics(v) for k, v in groups.items() if v}
    labels = {"claims": "Statements", "judged": "Judged", "false_caught": "False statements caught",
              "false_passed": "False statements passed as true", "true_confirmed": "True statements confirmed",
              "true_flagged": "True statements wrongly called false", "flag_precision": "When it says false, it is false"}
    md = ["# Claim-check benchmark", "", f"model `{model}` · {time.strftime('%Y-%m-%d')} · the rest are 'unproven'", "",
          "| Metric | " + " | ".join(summary) + " |", "|---" * (len(summary) + 1) + "|"]
    md += [f"| {label} | " + " | ".join(str(s[k]) for s in summary.values()) + " |" for k, label in labels.items()]
    kinds = defaultdict(list)
    for r in rows:
        if not r["label"]:
            kinds[r["kind"]].append(r["verdict"] == "contradicted")
    md += ["", "False statements caught, by kind of mistake:", "", "| Kind | Caught |", "|---|---|"]
    md += [f"| {k} | {sum(v)}/{len(v)} |" for k, v in sorted(kinds.items())]
    secs = sorted(r["seconds"] for r in rows)
    md += ["", f"Median {secs[len(secs) // 2]} s and {sum(r['tokens'] for r in rows) // len(rows):,} tokens per statement, "
           "checked one at a time.", "", "Reproduce: `python -m eval.claims`."]
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps({"model": model, "summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    (RESULTS_DIR / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

"""
Does a long answer arrive whole from the live demo?

    python eval/live.py [--api URL] [--runs 3]

Prints one line per run and exits 1 if a stream broke off. On GitHub the lines become annotations.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import httpx

QUESTION = {"source": "sindresorhus/ky",
            "question": "How does ky decide whether to retry a failed request, and what is the default limit?"}


def run(api: str) -> tuple[bool, str]:
    t0 = last = time.monotonic()
    gap, events, done, counts = 0.0, 0, False, None
    problem = "closed early"
    try:
        with httpx.stream("POST", f"{api}/api/ask/stream", json=QUESTION, timeout=httpx.Timeout(60, connect=20)) as r:
            if r.status_code != 200:
                return False, f"HTTP {r.status_code}"
            for line in r.iter_lines():
                if not line:
                    continue
                now = time.monotonic()
                gap, last = max(gap, now - last), now
                if line.startswith("data:"):
                    events += 1
                    ev = json.loads(line[5:])
                    if ev["type"] == "error":
                        problem = ev["message"]
                    if ev["type"] == "done":
                        done, counts = True, (ev.get("check") or {}).get("counts")
    except httpx.HTTPError as exc:
        problem = type(exc).__name__
    problem = " ".join(problem.split())
    return done, (f"{'done' if done else problem}, {events} events, last byte after {last - t0:.0f} s, "
                  f"longest silence {gap:.0f} s, verdicts {counts}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="https://codeagent-app.vercel.app")
    ap.add_argument("--runs", type=int, default=1)
    args = ap.parse_args()
    results = []
    for i in range(args.runs):
        ok, line = run(args.api)
        results.append(ok)
        level = "notice" if ok else "error"
        print(f"::{level} title=run {i + 1}::{line}" if os.getenv("GITHUB_ACTIONS") else f"{'ok  ' if ok else 'FAIL'} {line}", flush=True)
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

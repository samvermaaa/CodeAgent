"""
Where does the time go? Samples the real code paths and writes flame graphs plus a ranked list.

    python -m eval.profile                 # all three pinned repos, no model needed
    python -m eval.profile --out profile   # eval/results/profile.html and profile.md

Standard library only: a thread reads every other thread's stack each millisecond (wall-clock time).
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import tempfile
import threading
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from codeagent.claims import extract_claims
from codeagent.config import get_settings
from codeagent.index import build_index, is_stale, load_index, save_index
from codeagent.refs import occurrences
from codeagent.sources import open_source
from codeagent.tools import Toolbox
from codeagent.verify import Pack
from eval.common import EVAL_DIR, RESULTS_DIR, checkout, load_datasets

ROOT = str(Path(__file__).resolve().parent.parent)


class Sampler:
    """Stacks of the calling thread and its workers, sampled on a timer."""

    def __init__(self, interval: float = 0.001) -> None:
        self.interval, self.stacks, self.on = interval, Counter(), False

    def __enter__(self):
        self.on, self.t0 = True, time.perf_counter()
        self.main = threading.get_ident()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.on = False
        self.thread.join()
        self.seconds = time.perf_counter() - self.t0

    def _run(self):
        while self.on:
            frame = sys._current_frames().get(self.main)
            stack = []
            while frame is not None:
                stack.append(self._name(frame.f_code))
                frame = frame.f_back
            stack.reverse()
            cut = next((i for i, s in enumerate(stack) if s.startswith("profile.py:step_")), 0)
            if stack[cut:]:
                self.stacks[tuple(stack[cut:])] += 1
            time.sleep(self.interval)

    @staticmethod
    def _name(code) -> str:
        path = code.co_filename
        if not path.startswith(ROOT) or "venv" in path:
            return f"lib {os.path.basename(os.path.dirname(path))}/{os.path.basename(path)}:{code.co_name}"
        short = os.path.relpath(path, ROOT).replace("\\", "/")
        return f"{short.removeprefix('codeagent/').removeprefix('eval/')}:{code.co_name}"


def flame(stacks: Counter, seconds: float, title: str) -> str:
    """One flame graph as nested, absolutely placed divs. Width is share of time; hover shows the numbers."""
    total = sum(stacks.values()) or 1
    rows: list[str] = []
    depth_max = 0

    def draw(group: dict[tuple, int], depth: int, left: float) -> None:
        nonlocal depth_max
        kids: dict[str, dict[tuple, int]] = {}
        for st, n in group.items():
            if len(st) > depth:
                kids.setdefault(st[depth], {})[st] = n
        for name, sub in sorted(kids.items(), key=lambda kv: -sum(kv[1].values())):
            share = sum(sub.values()) / total
            if share >= 0.002:
                depth_max = max(depth_max, depth + 1)
                ours = name.split(":")[0] in OURS
                tip = f"{name}  {share:.1%}  {share * seconds * 1000:.0f} ms"
                rows.append(f'<i class="{"us" if ours else "lib"}" style="left:{left * 100:.3f}%;width:{share * 100:.3f}%;'
                            f'bottom:{depth * 19}px" title="{html.escape(tip)}">{html.escape(name)}</i>')
                draw(sub, depth + 1, left)
            left += share

    draw(dict(stacks), 0, 0.0)
    return (f"<section><h2>{html.escape(title)}</h2><p>{seconds * 1000:,.0f} ms, {total:,} samples</p>"
            f'<div class="f" style="height:{depth_max * 19}px">{"".join(rows)}</div></section>')


OURS = {p.name for p in (Path(ROOT) / "codeagent").glob("*.py")} | {"profile.py"}


def self_and_total(stacks: Counter) -> tuple[Counter, Counter]:
    """Per function of ours: time inside it including library calls it makes directly, and time below it."""
    own, total = Counter(), Counter()
    for st, n in stacks.items():
        ours = [s for s in st if s.split(":")[0] in OURS and not s.startswith("profile.py")]
        if ours:
            own[ours[-1]] += n
        for s in set(ours):
            total[s] += n
    return own, total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="profile")
    args = ap.parse_args()
    work = Path(tempfile.mkdtemp(prefix="codeagent-profile-"))
    settings = replace(get_settings(), cache_dir=work, embedder="none")
    steps: dict[str, tuple[Counter, float, int]] = {}

    def run(name: str, fn, calls: int) -> object:
        with Sampler() as s:
            out = fn()
        old, secs, n = steps.get(name, (Counter(), 0.0, 0))
        steps[name] = (old + s.stacks, secs + s.seconds, n + calls)
        print(f"{name:34} {s.seconds * 1000:8.0f} ms", flush=True)
        return out

    for ds in load_datasets(None):
        src = open_source(str(checkout(ds)), settings)
        claims = json.loads((EVAL_DIR / "datasets" / f"claims-{ds['name']}.json").read_text(encoding="utf-8"))["claims"]
        packs_for = extract_claims("\n\n".join(c["text"] for c in claims))
        questions = [q.get("question") or q["q"] for q in ds["questions"]]
        names = sorted({n for q in packs_for for n in __import__("codeagent.verify", fromlist=["x"]).mentioned_names(q)})[:20]

        def step_build(src=src):
            return build_index(src, settings)

        idx = run("Build an index", step_build, 1)

        def step_save(idx=idx):
            return save_index(idx, settings)

        run("Save it", step_save, 1)

        def step_load(idx=idx):
            return load_index(settings, idx.source.repo_id)

        idx = run("Load a saved index", step_load, 1)

        def step_stale(idx=idx):
            return is_stale(idx, settings)

        run("Check a folder for edits", step_stale, 1)

        def step_first(idx=idx):
            return idx.search("warm up")

        run("First search (builds BM25)", step_first, 1)

        def step_search(idx=idx, questions=questions):
            for q in questions:
                idx.search(q)

        run("Search", step_search, len(questions))

        def step_refs(idx=idx, names=names):
            for n in names:
                occurrences(idx, n)

        run("Find references", step_refs, len(names))

        def step_grep(idx=idx):
            box = Toolbox(idx)
            for p in ("return", r"func\w* \w+Error", "TODO", r"def .*config"):
                box.call("grep", {"pattern": p})

        run("grep", step_grep, 4)

        def step_packs(idx=idx, claims=packs_for):
            for c in claims:
                Pack(c, idx).render()

        run("Gather evidence for a statement", step_packs, len(packs_for))
    write(steps, args.out)


def write(steps: dict, name: str) -> None:
    spots = []
    for step, (stacks, secs, calls) in steps.items():
        own, total = self_and_total(stacks)
        n = sum(stacks.values()) or 1
        for fn, k in own.items():
            spots.append((k / n * secs * 1000, fn, step, k / n, total[fn] / n, calls))
    spots.sort(reverse=True)
    md = ["# Where the time goes", "", "Three pinned repos, BM25 only, no model calls. Flame graphs: `profile.html`.", "",
          "| Step | Calls | Total ms | ms per call |", "|---|---|---|---|"]
    md += [f"| {s} | {c} | {t * 1000:,.0f} | {t * 1000 / c:,.1f} |" for s, (_, t, c) in sorted(steps.items(), key=lambda x: -x[1][1])]
    md += ["", "## Worst bottlenecks", "", "| # | Function | Step | Own ms | Share of step |", "|---|---|---|---|---|"]
    md += [f"| {i} | `{f}` | {s} | {ms:,.0f} | {share:.0%} |" for i, (ms, f, s, share, _, _) in enumerate(spots[:15], 1)]
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    page = ["<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'><title>CodeAgent flame graphs</title><style>"
            "body{font:15px/1.5 system-ui;margin:24px;color:#14161a;background:#fff}h2{font-size:17px;margin:28px 0 0}p{margin:2px 0 8px;color:#4a505a}"
            ".f{position:relative;min-width:900px}section{overflow-x:auto}.f i{position:absolute;height:18px;font:12px/18px ui-monospace,Consolas,monospace;"
            "white-space:nowrap;overflow:hidden;box-sizing:border-box;border-right:1px solid #fff;padding-left:3px;color:#14161a}"
            ".us{background:#f2a65a}.lib{background:#d5d9e0}</style><h1>CodeAgent flame graphs</h1>"
            "<p>Width is time, callers below callees. Orange is CodeAgent, grey is libraries. Hover a bar for its numbers.</p>"]
    page += [flame(st, t, f"{s} ({c} call{'s' if c > 1 else ''})") for s, (st, t, c) in sorted(steps.items(), key=lambda x: -x[1][1])]
    (RESULTS_DIR / f"{name}.html").write_text("".join(page), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

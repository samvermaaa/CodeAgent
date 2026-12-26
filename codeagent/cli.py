"""`codeagent` command line: index, ask, chat, verify, search, assess, repos, serve, mcp."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import NoReturn

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn
from rich.table import Table
from rich.text import Text

from codeagent import __version__
from codeagent.config import Settings, get_settings

app = typer.Typer(add_completion=False, no_args_is_help=True, rich_markup_mode="rich",
                  help="CodeAgent: check what an AI, a README or a pull request says about code against the code itself.")
console = Console()
err = Console(stderr=True)
RepoOpt = typer.Option(".", "--repo", "-r", help="Local path, git URL, or GitHub owner/repo\\[@ref].")


def _settings(embedder: str | None = None, provider: str | None = None, model: str | None = None) -> Settings:
    s = get_settings()
    if embedder:
        s = replace(s, embedder=embedder)
    if provider or model:
        s = replace(s, llm_provider=provider or s.llm_provider, llm_model=model or "")
    return s


def _one_of(option: str, value: str, *allowed: str) -> None:
    if value not in allowed:
        err.print(f"[red]Error:[/red] {option} is one of: {', '.join(allowed)}")
        raise typer.Exit(2)


def _missing(extra: str, exc: ImportError) -> NoReturn:
    err.print(f"[red]Error:[/red] {escape(str(exc))}. Install it with:\n"
              f'  pip install "codeagent\\[{extra}] @ git+https://github.com/samvermaaa/CodeAgent"', soft_wrap=True)
    raise typer.Exit(2) from exc


def _llm(settings: Settings):
    """The configured model, or a clear message about what is missing."""
    from codeagent.llm import create_llm

    try:
        return create_llm(settings)
    except ImportError as exc:
        _missing(settings.llm_provider, exc)
    except ValueError as exc:
        err.print(f"[red]Error:[/red] {exc}. Set it in the environment or in ~/.config/codeagent/.env. Without a key, `verify --static` still checks cited files and lines.")
        raise typer.Exit(2) from exc


def _load(repo: str, settings: Settings, refresh: bool = False):
    from codeagent.index import get_index
    from codeagent.sources import SourceError

    with Progress(TextColumn("[bold]{task.description}"), BarColumn(), TaskProgressColumn(),
                  console=err, transient=True) as progress:
        task = progress.add_task("Loading", total=None)

        def on_progress(stage: str, done: int, total: int) -> None:
            progress.update(task, description=stage.capitalize(), completed=done, total=total or None)

        try:
            return get_index(repo, settings, refresh=refresh, progress=on_progress)
        except SourceError as exc:
            err.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(2) from exc


@app.command()
def index(source: str = typer.Argument(..., help="Local path, git URL, or owner/repo\\[@ref]."),
          refresh: bool = typer.Option(False, "--refresh", help="Re-fetch and re-index (incremental embeddings)."),
          embedder: str | None = typer.Option(None, help="auto | none | local | openai | gemini")) -> None:
    """Index a repository (clones remote repos, honours .gitignore)."""
    idx = _load(source, _settings(embedder), refresh=refresh)
    s = idx.summary()
    langs = ", ".join(f"{k} ({v:,})" for k, v in list(s["languages"].items())[:5])
    console.print(Panel.fit(
        f"[bold]{s['name']}[/bold] {('@ ' + s['commit'][:12]) if s['commit'] else ''}\n"
        f"{s['files']:,} files · {s['chunks']:,} chunks · {s['symbols']:,} symbols · {s['lines']:,} lines\n"
        f"Languages: {langs}\nSearch modes: {', '.join(s['modes'])} · built in {s['index_seconds']}s\n"
        f"[dim]repo id: {s['repo_id']}[/dim]", title="Indexed", border_style="green"))


def _render_event(ev: dict) -> None:
    if ev["type"] == "claims":
        console.print(f"[cyan]→ verify[/cyan]([dim]{len(ev['claims'])} statements against the code[/dim])")
    if ev["type"] == "thought":
        console.print(Text(ev["text"][:300], style="dim italic"))
    elif ev["type"] == "tool_call":
        args = ", ".join(f"{k}={json.dumps(v)}" for k, v in ev["args"].items())
        console.print(f"[cyan]→ {ev['name']}[/cyan]", Text(f"({args[:140]})", style="dim"), sep="")
    elif ev["type"] == "tool_result":
        console.print(Text(f"  {'✓' if ev['ok'] else '✗'} {ev['summary']}", style="green" if ev["ok"] else "red"))


STYLES = {"supported": "green", "contradicted": "red", "miscited": "yellow", "unproven": "cyan", "unchecked": "dim"}


def _render_claims(claims: list[dict]) -> None:
    """Everything that is not simply supported, worst first."""
    from codeagent.verify import NO_MODEL

    order = list(STYLES)
    if any(c["reason"] == NO_MODEL for c in claims):
        console.print("[dim]No model was used: only cited files, lines and names were checked.[/dim]")
    for c in sorted((c for c in claims if c["verdict"] != "supported" and c["reason"] != NO_MODEL), key=lambda c: (order.index(c["verdict"]), c["line"])):
        style = STYLES[c["verdict"]]
        console.print(f"[{style}]● {c['verdict']}[/] ", Text(" ".join(c["text"].split())[:240]), sep="")
        detail = c["correction"] or c["reason"]
        if detail:
            console.print(Text("    " + " ".join(detail.split())[:400], style="dim"))
        if ev := c["evidence"]:
            console.print(Text(f"    {ev['path']}:{ev['start']}" + (f"-{ev['end']}" if ev["end"] != ev["start"] else ""), style="dim"))


def _tally(counts: dict[str, int]) -> str:
    return " · ".join(f"[{STYLES[v]}]{n} {v}[/]" for v, n in counts.items() if n) or "no checkable statements"


def _render_answer(done: dict) -> None:
    console.print()
    console.print(Markdown(done["answer"]))
    cites = done["citations"]
    if cites:
        grounded = sum(c["grounded"] for c in cites)
        bad = [c for c in cites if not c["valid"]]
        console.print(f"\n[dim]{len(cites)} citations · {grounded} grounded in retrieved code"
                      + (f" · [red]{len(bad)} invalid[/red]" if bad else "") + "[/dim]")
    if done.get("check"):
        console.print("Checked against the code: " + _tally(done["check"]["counts"])
                      + (" [dim](the draft was corrected)[/dim]" if done["repaired"] else ""))
        _render_claims([c for c in done["check"]["claims"] if c["verdict"] != "unchecked"])
    u = done["usage"] or {}
    console.print(f"[dim]{done['model']} · {done['steps']} tool rounds · {done['llm_calls']} LLM calls · "
                  f"{u.get('input_tokens', 0):,} in / {u.get('output_tokens', 0):,} out tokens · "
                  f"{done['latency_ms'] / 1000:.1f}s[/dim]")


@app.command()
def ask(question: str = typer.Argument(...), repo: str = RepoOpt,
        as_json: bool = typer.Option(False, "--json", help="Print the full result as JSON."),
        max_steps: int | None = typer.Option(None, help="Tool-round budget."),
        provider: str | None = typer.Option(None, help="gemini | openai | anthropic"),
        model: str | None = typer.Option(None),
        verify: bool = typer.Option(True, help="Check every statement in the answer against the code.")) -> None:
    """Ask one question; streams the agent's tool calls, then the cited and checked answer."""
    from codeagent.agent import stream_agent

    s = _settings(provider=provider, model=model)
    idx = _load(repo, s)
    done = {}
    for ev in stream_agent(question, idx, _llm(s), max_steps or s.max_steps, top_k=s.top_k, verify=verify):
        if ev["type"] == "done":
            done = ev
        elif not as_json:
            _render_event(ev)
    if as_json:
        print(json.dumps(done, indent=2))
    else:
        _render_answer(done)


@app.command()
def chat(repo: str = RepoOpt, provider: str | None = typer.Option(None), model: str | None = typer.Option(None)) -> None:
    """Interactive session with follow-up questions."""
    from codeagent.agent import stream_agent
    from codeagent.llm import LLMError

    s = _settings(provider=provider, model=model)
    llm = _llm(s)
    idx = _load(repo, s)
    history: list[dict[str, str]] = []
    console.print(f"[bold]{idx.source.name}[/bold] ready. Ask anything; Ctrl+C or 'exit' to quit.")
    while True:
        try:
            q = console.input("\n[bold magenta]›[/bold magenta] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("exit", "quit", ":q"):
            break
        if not q:
            continue
        try:
            for ev in stream_agent(q, idx, llm, s.max_steps, history, s.top_k):
                if ev["type"] == "done":
                    _render_answer(ev)
                    history += [{"role": "user", "content": q}, {"role": "assistant", "content": ev["answer"]}]
                else:
                    _render_event(ev)
        except LLMError as exc:  # one failed question does not end the session
            err.print(f"[red]Error:[/red] {escape(str(exc))}")


@app.command()
def verify(files: list[Path] = typer.Argument(None, help="Text or Markdown files to check; - or nothing reads stdin."),
           repo: str = RepoOpt,
           fmt: str = typer.Option("text", "--format", "-f", help="text | md | json | sarif"),
           out: Path | None = typer.Option(None, "--out", "-o", help="Write the report to a file instead of stdout."),
           sarif: Path | None = typer.Option(None, "--sarif", help="Also write a SARIF report to this file."),
           fail_on: str = typer.Option("", help="Exit with code 1 on any of these, e.g. 'contradicted,miscited'."),
           static: bool = typer.Option(False, "--static", help="No model: only check that cited files and lines exist."),
           provider: str | None = typer.Option(None, help="gemini | openai | anthropic"),
           model: str | None = typer.Option(None)) -> None:
    """Check what an AI answer, README or PR text says about a repo against its code."""
    from codeagent import verify as V

    wanted = {v.strip() for v in fail_on.split(",") if v.strip()}
    if fmt not in ("text", "md", "json", "sarif") or not wanted <= set(V.VERDICTS):
        err.print("[red]Error:[/red] --format is text, md, json or sarif; --fail-on takes " + ", ".join(V.VERDICTS))
        raise typer.Exit(2)
    texts: dict[str, str] = {}
    for f in files or [Path("-")]:
        try:
            texts[str(f)] = sys.stdin.read().lstrip("\ufeff") if str(f) == "-" else f.read_text(encoding="utf-8-sig", errors="replace")
        except OSError as exc:
            err.print(f"[red]Error:[/red] cannot read {f}: {exc.strerror}")
            raise typer.Exit(2) from exc
    s = _settings(provider=provider, model=model)
    llm = None if static else _llm(s)
    s = replace(s, embedder="none")  # keyword search finds the code; embedding a repo first takes a minute on a CPU
    idx = _load(repo, s)
    reports = {}
    for name, text in texts.items():
        if name != "-":
            err.print(f"[dim]Checking {name}[/dim]")
        reports[name] = V.verify_text(text, idx, llm)
    if sarif:
        sarif.write_text(json.dumps(V.to_sarif(reports, __version__), indent=2, ensure_ascii=False), encoding="utf-8")
    if fmt == "text" and out is None:
        for name, rep in reports.items():
            if len(reports) > 1:
                console.print(f"\n[bold]{name}[/bold]")
            console.print(_tally(rep.counts))
            _render_claims([c.to_dict() for c in rep.claims])
    else:
        body = {"json": lambda: json.dumps({n: r.to_dict() for n, r in reports.items()}, indent=2, ensure_ascii=False),
                "sarif": lambda: json.dumps(V.to_sarif(reports, __version__), indent=2, ensure_ascii=False),
                }.get(fmt, lambda: "\n".join(V.to_markdown(r, f"Claim check: {n}" if n != "-" else "Claim check")
                                             for n, r in reports.items()))()
        if out:
            out.write_text(body + "\n", encoding="utf-8")
            err.print(f"[green]Wrote {escape(str(out))}[/green]")
        else:
            sys.stdout.write(body + "\n")
    claims = [c for r in reports.values() for c in r.claims]
    if any(c.verdict in wanted for c in claims):
        raise typer.Exit(1)
    if llm is not None and claims and all(c.verdict == "unchecked" for c in claims):
        err.print(f"[red]Error:[/red] nothing could be checked: {claims[0].reason}")  # never a silent green
        raise typer.Exit(2)


@app.command()
def search(query: str = typer.Argument(...), repo: str = RepoOpt, k: int = typer.Option(8, "-k"),
           mode: str = typer.Option("auto", help="auto | bm25 | dense | hybrid")) -> None:
    """Retrieval only (no LLM): show the best-matching chunks."""
    _one_of("--mode", mode, "auto", "bm25", "dense", "hybrid")
    idx = _load(repo, _settings())
    if mode != "auto" and mode not in idx.modes:
        err.print(f"[red]Error:[/red] --mode {mode} needs an embedder; install codeagent\\[local] or set EMBEDDER")
        raise typer.Exit(2)
    table = Table(show_header=True, header_style="bold")
    for col in ("#", "location", "symbol", "score"):
        table.add_column(col, overflow="fold")
    for i, h in enumerate(idx.search(query, k=k, mode=mode), 1):
        table.add_row(str(i), Text(f"{h.chunk.path}:{h.chunk.start}-{h.chunk.end}"), Text(h.chunk.symbol or h.chunk.kind),
                      f"{h.score:.3f}")
    console.print(table)


@app.command()
def assess(repo: str = RepoOpt,
           fmt: str = typer.Option("md", "--format", "-f", help="md | json | sarif"),
           out: Path | None = typer.Option(None, "--out", "-o", help="Write to a file instead of stdout."),
           summary: bool = typer.Option(False, "--summary", help="Add an LLM-written executive summary.")) -> None:
    """Static health report: complexity, hotspots, risky patterns, secrets, tests, hygiene."""
    from codeagent import assess as A

    _one_of("--format", fmt, "md", "json", "sarif")
    s = _settings("none")  # the report reads the code; it never searches by meaning
    idx = _load(repo, s)
    llm = None
    if summary:
        llm = _llm(s)
    report = A.assess(idx, llm)
    text = {"md": lambda: A.to_markdown(report), "json": lambda: json.dumps(report, indent=2),
            "sarif": lambda: json.dumps(A.to_sarif(report), indent=2)}[fmt]()
    if out:
        out.write_text(text, encoding="utf-8")
        err.print(f"[green]Wrote {escape(str(out))}[/green]")
    elif fmt == "md" and sys.stdout.isatty():
        console.print(Markdown(text))
    else:
        sys.stdout.write(text + "\n")


@app.command()
def repos() -> None:
    """List indexed repositories."""
    from codeagent.index import list_indexes

    rows = list_indexes(get_settings())
    if not rows:
        console.print("No repositories indexed yet. Try: [bold]codeagent index owner/repo[/bold]")
        return
    table = Table("repo id", "name", "commit", "files", "chunks", "embedder")
    for r in rows:
        table.add_row(r["repo_id"], r["name"], (r["commit"] or "")[:10], str(r.get("files")), str(r.get("chunks")),
                      r["embedder"] or "bm25 only")
    console.print(table)


@app.command()
def rm(repo_id: str) -> None:
    """Delete an index (the source checkout cache is kept)."""
    from codeagent.index import delete_index

    if not delete_index(get_settings(), repo_id):
        err.print(f"[red]Error:[/red] no index with id {repo_id!r}. `codeagent repos` lists them.")
        raise typer.Exit(2)
    console.print("Deleted.")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    """Run the HTTP API (FastAPI)."""
    import uvicorn

    uvicorn.run("codeagent.api:app", host=host, port=port, reload=reload)


@app.command()
def mcp(repo: str | None = typer.Option(None, "--repo", "-r", help="Default repo for tools that omit it."),
        transport: str = typer.Option("stdio", help="stdio | streamable-http")) -> None:
    """Run as an MCP server so Claude Code, Cursor, etc. can use CodeAgent's tools."""
    from codeagent.mcp_server import build_server

    try:
        server = build_server(repo)
    except ImportError as exc:
        _missing("mcp", exc)
    server.run(transport=transport)


@app.command()
def version() -> None:
    """Print the version."""
    console.print(__version__)


def main() -> None:  # console_scripts entry point
    from codeagent.llm import LLMError
    from codeagent.sources import SourceError

    for stream in (sys.stdin, sys.stdout, sys.stderr):  # Windows pipes default to a code page without most symbols
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        app()
    except (LLMError, SourceError, OSError) as exc:
        err.print("[red]Error:[/red]", Text(str(exc)[:600]))
        sys.exit(2)


if __name__ == "__main__":
    main()

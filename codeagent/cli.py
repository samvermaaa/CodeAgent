"""`codeagent` command line: index, ask, chat, search, assess, repos, serve, mcp."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn
from rich.table import Table

from codeagent import __version__
from codeagent.config import Settings, get_settings

app = typer.Typer(add_completion=False, no_args_is_help=True, rich_markup_mode="rich",
                  help="CodeAgent: ask questions about, and assess, any codebase.")
console = Console()
err = Console(stderr=True)
RepoOpt = typer.Option(".", "--repo", "-r", help="Local path, git URL, or GitHub owner/repo[@ref].")


def _settings(embedder: str | None = None, provider: str | None = None, model: str | None = None) -> Settings:
    s = get_settings()
    if embedder:
        s = replace(s, embedder=embedder)
    if provider or model:
        s = replace(s, llm_provider=provider or s.llm_provider, llm_model=model or "")
    return s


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
def index(source: str = typer.Argument(..., help="Local path, git URL, or owner/repo[@ref]."),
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
    if ev["type"] == "thought":
        console.print(f"[dim italic]{ev['text'][:300]}[/dim italic]")
    elif ev["type"] == "tool_call":
        args = ", ".join(f"{k}={json.dumps(v)}" for k, v in ev["args"].items())
        console.print(f"[cyan]→ {ev['name']}[/cyan]([dim]{args[:140]}[/dim])")
    elif ev["type"] == "tool_result":
        console.print(f"  [{'green' if ev['ok'] else 'red'}]✓ {ev['summary']}[/]")


def _render_answer(done: dict) -> None:
    console.print()
    console.print(Markdown(done["answer"]))
    cites = done["citations"]
    if cites:
        grounded = sum(c["grounded"] for c in cites)
        bad = [c for c in cites if not c["valid"]]
        console.print(f"\n[dim]{len(cites)} citations · {grounded} grounded in retrieved code"
                      + (f" · [red]{len(bad)} invalid[/red]" if bad else "") + "[/dim]")
    u = done["usage"] or {}
    console.print(f"[dim]{done['model']} · {done['steps']} tool rounds · {done['llm_calls']} LLM calls · "
                  f"{u.get('input_tokens', 0):,} in / {u.get('output_tokens', 0):,} out tokens · "
                  f"{done['latency_ms'] / 1000:.1f}s[/dim]")


@app.command()
def ask(question: str = typer.Argument(...), repo: str = RepoOpt,
        as_json: bool = typer.Option(False, "--json", help="Print the full result as JSON."),
        max_steps: int | None = typer.Option(None, help="Tool-round budget."),
        provider: str | None = typer.Option(None, help="gemini | openai | anthropic"),
        model: str | None = typer.Option(None)) -> None:
    """Ask one question; streams the agent's tool calls, then the cited answer."""
    from codeagent.agent import stream_agent
    from codeagent.llm import create_llm

    s = _settings(provider=provider, model=model)
    idx = _load(repo, s)
    done = {}
    for ev in stream_agent(question, idx, create_llm(s), max_steps or s.max_steps, top_k=s.top_k):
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
    from codeagent.llm import create_llm

    s = _settings(provider=provider, model=model)
    idx = _load(repo, s)
    llm = create_llm(s)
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
        for ev in stream_agent(q, idx, llm, s.max_steps, history, s.top_k):
            if ev["type"] == "done":
                _render_answer(ev)
                history += [{"role": "user", "content": q}, {"role": "assistant", "content": ev["answer"]}]
            else:
                _render_event(ev)


@app.command()
def search(query: str = typer.Argument(...), repo: str = RepoOpt, k: int = typer.Option(8, "-k"),
           mode: str = typer.Option("auto", help="auto | bm25 | dense | hybrid")) -> None:
    """Retrieval only (no LLM): show the best-matching chunks."""
    idx = _load(repo, _settings())
    table = Table(show_header=True, header_style="bold")
    for col in ("#", "location", "symbol", "score"):
        table.add_column(col)
    for i, h in enumerate(idx.search(query, k=k, mode=mode), 1):
        table.add_row(str(i), f"{h.chunk.path}:{h.chunk.start}-{h.chunk.end}", h.chunk.symbol or h.chunk.kind,
                      f"{h.score:.3f}")
    console.print(table)


@app.command()
def assess(repo: str = RepoOpt,
           fmt: str = typer.Option("md", "--format", "-f", help="md | json | sarif"),
           out: Path | None = typer.Option(None, "--out", "-o", help="Write to a file instead of stdout."),
           summary: bool = typer.Option(False, "--summary", help="Add an LLM-written executive summary.")) -> None:
    """Static health report: complexity, hotspots, risky patterns, secrets, tests, hygiene."""
    from codeagent import assess as A

    s = _settings()
    idx = _load(repo, s)
    llm = None
    if summary:
        from codeagent.llm import create_llm

        llm = create_llm(s)
    report = A.assess(idx, llm)
    text = {"md": lambda: A.to_markdown(report), "json": lambda: json.dumps(report, indent=2),
            "sarif": lambda: json.dumps(A.to_sarif(report), indent=2)}[fmt]()
    if out:
        out.write_text(text, encoding="utf-8")
        err.print(f"[green]Wrote {out}[/green]")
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

    console.print("Deleted." if delete_index(get_settings(), repo_id) else "No such index.")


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

    build_server(repo).run(transport=transport)


@app.command()
def version() -> None:
    """Print the version."""
    console.print(__version__)


def main() -> None:  # console_scripts entry point
    app()


if __name__ == "__main__":
    main()

# CodeAgent

**Ask questions about any codebase and get answers that cite the exact lines, checked against the files.**

CodeAgent indexes a GitHub repo or a local folder, then runs a tool-using agent over it: it searches,
opens files and follows symbols until it can answer. Every `path:start-end` it writes is checked
afterwards: the file must exist, the lines must exist, and the agent must actually have read them.

It runs as a CLI, an HTTP API with streamed steps, and an MCP server for your editor. A static
`assess` pass reports secrets, risky calls, complexity and churn as Markdown, JSON or SARIF.

[![ci](https://github.com/samvermaaa/CodeAgent/actions/workflows/ci.yml/badge.svg)](https://github.com/samvermaaa/CodeAgent/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![license](https://img.shields.io/badge/license-MIT-green)

## Benchmarks

Every number here comes from the scripts in [`eval/`](eval), on 50 hand-labelled questions over three
repos pinned to a commit (Python, TypeScript and Go). Rerun them yourself; nothing is quoted from elsewhere.

### Retrieval: does the file that holds the answer come back?

| Config | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|
| v1 (embeddings only, Python/MD/JSON files) | 0.16 | 0.34 | 0.40 | 0.24 |
| BM25, code-aware tokens | 0.42 | 0.90 | 0.98 | 0.61 |
| Dense, MiniLM | 0.64 | 0.94 | 0.98 | 0.78 |
| **Hybrid (BM25 + MiniLM, RRF), source-first** | **0.66** | **0.96** | **0.98** | **0.80** |
| Hybrid (BM25 + BGE-small), source-first | 0.62 | 0.96 | 1.00 | 0.76 |
| Hybrid (BM25 + BGE-small), no prior | 0.40 | 0.88 | 0.94 | 0.59 |

Per repo, MRR@10 for v1 against hybrid: cobra (Go) 0.00 to 0.92, FounderOS (Python) 0.60 to 0.81,
ky (TypeScript) 0.00 to 0.66. v1 scores zero on Go and TypeScript because it could not index them.
Full tables, latencies and the BGE runs: [`eval/results/retrieval.md`](eval/results/retrieval.md).

### The agent end to end: does the answer cite the right lines?

The same 50 questions sent to the live demo at <https://codeagent-app.vercel.app>, which runs
`nvidia/nemotron-3.5-super-vl-120b-a12b` through NVIDIA's OpenAI-compatible API with BM25 retrieval and at
most 6 tool rounds. 46 were answered; 4 failed on the client's network (3 dropped connections, 1 timeout)
and are left out of the rates.

| Metric | Value |
|---|---|
| Answer cites a file that holds the answer | 0.935 |
| Answers with at least one citation | 0.957 |
| Citations that exist (file and line range) | 0.970 |
| Citations grounded in lines the agent read | 0.968 |
| Tool rounds / LLM calls per answer | 3.2 / 4.2 |
| Latency p50 / p95 | 16.2 s / 44.0 s |

Raw rows: [`eval/results/agent.json`](eval/results/agent.json).

```bash
python -m eval.retrieval            # checks out the pinned repos into eval/.repos and runs every config
python -m eval.agent --embedder none  # end-to-end: answer file recall, citation validity and grounding (needs an LLM key)
python -m eval.agent --api https://codeagent-app.vercel.app  # the same, against a deployed server and its model
```

## How it works

```mermaid
flowchart LR
    S[Source: local path, git URL, owner/repo@ref] --> F[List files<br/>git ls-files or .gitignore,<br/>skip secrets, vendored, binary]
    F --> C[Chunk by symbol<br/>tree-sitter: py, js, ts, tsx, go, rs, java<br/>line windows for the rest]
    C --> I[(Index on disk<br/>BM25 + float16 vectors<br/>symbols, per-file hashes)]
    Q[Question] --> A{Agent loop<br/>LangGraph}
    A -- tool calls, in parallel --> T[search_code · grep · read_file<br/>list_dir · find_symbol<br/>find_references · repo_overview]
    T --> I
    T -- results + evidence --> A
    A -- answer --> V[Verify citations<br/>valid: file + lines exist<br/>grounded: lines were read]
    V --> R[Answer + checked citations]
```

- **Chunking.** Functions, methods and classes become chunks with their decorators and doc comments.
  Large classes split into a header plus members; module-level code keeps its own chunks. Line
  numbers are exact because files are split on `\n` only.
- **Retrieval.** BM25 over code-aware tokens (camelCase and snake_case split, light stemming) and
  optional dense embeddings (local sentence-transformers, OpenAI or Gemini), fused with reciprocal
  rank fusion. Tests and docs are down-weighted unless the question asks for them; that prior alone
  takes MRR@10 from 0.47 to 0.61 for BM25 and from 0.59 to 0.76 for the BGE hybrid.
- **Incremental indexing.** Re-indexing re-embeds only chunks from files whose content hash changed.
- **Agent.** Seven tools, parallel tool calls, a step budget that forces a final answer, and a system
  prompt that requires `path:start-end` citations. Gemini, any OpenAI-compatible endpoint and
  Anthropic are supported, with retries.
- **Citation check.** Each citation is marked `valid` (the file and line range exist) and `grounded`
  (it overlaps lines a tool showed the model). Links point at the exact commit on GitHub.
- **Safety.** Remote hosts are allow-listed, archives are extracted with path-traversal checks, secret
  files (`.env`, keys, credentials) are never indexed, and paths are resolved inside the repo root.

## Quick start

```bash
pip install "codeagent[local] @ git+https://github.com/samvermaaa/CodeAgent"
export GEMINI_API_KEY=...            # or OPENAI_API_KEY / ANTHROPIC_API_KEY with LLM_PROVIDER

codeagent index spf13/cobra
codeagent ask "How is the bash completion script generated?" -r spf13/cobra
codeagent search "required flag groups" -r spf13/cobra     # retrieval only, no LLM
codeagent chat -r .                                         # follow-up questions on the current folder
codeagent assess -r . --format sarif -o codeagent.sarif     # upload to GitHub code scanning
```

Without the `local` extra it ranks with BM25 only. Configuration lives in environment variables; see
[`.env.example`](.env.example).

### HTTP API

```bash
codeagent serve --port 8000
curl -N localhost:8000/api/ask/stream -H "Content-Type: application/json" \
  -d '{"source": "spf13/cobra", "question": "Where are positional argument validators defined?"}'
```

| Endpoint | What it does |
|---|---|
| `GET /api/health` | Version, model and whether a key is configured |
| `POST /api/index` | Fetch and index a source |
| `POST /api/search` | Retrieval only (`bm25`, `dense`, `hybrid` or `auto`) |
| `POST /api/ask` | Full answer with citations, usage and latency |
| `POST /api/ask/stream` | The same as server-sent events: `repo`, `thought`, `tool_call`, `tool_result`, `answer`, `done` |
| `POST /api/assess` | Static report as JSON, Markdown or SARIF |
| `GET /api/file` | Lines of one indexed file |

Callers can bring their own model key per request with `X-LLM-Provider`, `X-LLM-Key` and
`X-LLM-Model`; a caller's OpenAI key is only ever sent to api.openai.com. Set `CODEAGENT_API_KEY` to require a bearer token; `/api/ask` is rate limited per client.

### MCP server

```bash
codeagent mcp --repo .
```

For Claude Code: `claude mcp add codeagent -- codeagent mcp --repo /path/to/repo`. Tools:
`search_code`, `find_symbol`, `find_references`, `grep`, `read_file`, `repo_overview`, `assess_repo`.

### Docker

```bash
docker build -t codeagent .
docker run -p 8000:8000 -e GEMINI_API_KEY=... codeagent
```

## Deploying the demo site

`site/` is a static page with a live demo that calls `/api/ask/stream`. `api/index.py` serves the
FastAPI app as a Vercel Python function (see [`vercel.json`](vercel.json)). Set the model in the
project's environment variables, or let visitors bring their own key. The live demo uses NVIDIA:
`LLM_PROVIDER=openai`, `OPENAI_BASE_URL=https://integrate.api.nvidia.com/v1`,
`LLM_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b` and `OPENAI_API_KEY`. Pick a model that writes
`path:start-end` citations: several fast models answer well but cite nothing the checker can verify.

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,mcp,anthropic,local]"
pytest            # 57 tests, no network or API key needed (a scripted LLM drives the agent tests)
ruff check codeagent eval tests api
```

## License

MIT

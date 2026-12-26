# CodeAgent

**Find out whether what an AI says about your code is true.**

[![ci](https://github.com/samvermaaa/CodeAgent/actions/workflows/ci.yml/badge.svg)](https://github.com/samvermaaa/CodeAgent/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![license](https://img.shields.io/badge/license-MIT-green)

[![The CodeAgent site: a statement about cobra is contradicted, with the line of code that decides it](docs/screenshot.png)](https://codeagent-app.vercel.app)

Give CodeAgent an answer from ChatGPT, Claude or Copilot, a README or a pull request text. It checks every
statement against the code and shows the lines that decide it:

```console
$ codeagent verify answer.md -r spf13/cobra
1 supported · 1 contradicted
● contradicted When a user mistypes a command, cobra suggests similar ones, using a Levenshtein distance of 3 by default.
    When a user mistypes a command, cobra suggests similar ones, using a Levenshtein distance of 2 by default.
    command.go:786
```

It also answers questions about any repo, and checks its own answer the same way before you see the final version.
Try both at **<https://codeagent-app.vercel.app>**.

## Quick start

```bash
pip install git+https://github.com/samvermaaa/CodeAgent
export GEMINI_API_KEY=...            # or OPENAI_API_KEY with LLM_PROVIDER=openai

codeagent verify README.md -r .                                             # is my README still true?
pbpaste | codeagent verify -r spf13/cobra                                   # a copied answer (Windows: Get-Clipboard)
codeagent ask "How is the bash completion script generated?" -r spf13/cobra
codeagent assess -r . --format sarif -o codeagent.sarif                     # static report, no model
```

For Claude, install `"codeagent[anthropic] @ git+https://github.com/samvermaaa/CodeAgent"` and set `ANTHROPIC_API_KEY`
and `LLM_PROVIDER=anthropic`.

No key? `codeagent verify --static` still checks that every cited file and line exists. Any OpenAI-compatible
endpoint works, including a local one. Settings can live in `~/.config/codeagent/.env`
([all of them](.env.example)). A `.env` in the current folder is never read: it belongs to the repo being checked.

### In your editor (MCP)

```bash
pip install "codeagent[mcp] @ git+https://github.com/samvermaaa/CodeAgent"
claude mcp add codeagent -- codeagent mcp --repo /path/to/repo
```

`verify_answer` lets your assistant check itself before it answers you. It needs no key: without one, it hands
the evidence and the rules to the assistant's own model. The other tools are `search_code`, `find_symbol`,
`find_references`, `grep`, `read_file`, `repo_overview` and `assess_repo`.

### In CI (GitHub Action)

```yaml
- uses: actions/checkout@v4
- uses: samvermaaa/CodeAgent@v3.1.0
  with:
    files: |
      README.md
      docs/**/*.md
    fail-on: contradicted,miscited
  env:
    GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
```

The report lands in the job summary. Set `static: true` to run without a key, `text: ${{ github.event.pull_request.body }}` to check the pull request itself, or `sarif: codeagent.sarif` for code scanning.

## How a statement is checked

```mermaid
flowchart LR
    T[Answer, README,<br/>PR text] --> C[Split into<br/>statements]
    C --> E[Gather evidence<br/>cited lines, definitions,<br/>callers, defaults]
    E --> J{Judge<br/>LLM}
    J -- supported --> P[Prove it<br/>quote must be in the repo<br/>and must be code]
    J -- doubt --> L[Second look<br/>with search tools]
    L --> P
    P --> V[supported · contradicted<br/>miscited · unproven]
```

| Verdict | Meaning |
|---|---|
| supported | The code shows it |
| contradicted | The code shows something else; you get the correction |
| miscited | True, but the cited lines do not exist or do not show it |
| unproven | No code found that settles it |

- **The model is not taken at its word.** A verdict counts only with a quote that is really in the repo, or a
  fact computed from the syntax tree such as "nothing calls `run_check`".
- **Code beats comments.** A docstring that says "runs every 24 hours" proves nothing if no code schedules it.
- **Accusations need two votes.** A statement is called contradicted only after a second look with search tools.
- **Wrong answers get fixed.** In `ask`, contradicted statements are rewritten once and checked again.

## Benchmarks

Every number comes from a script in [`eval/`](eval) on three repos pinned to a commit (Python, TypeScript, Go).

### Can it tell true statements from false ones?

120 hand-labelled statements, half of them false in one checkable way, each sent to the live demo and its model
(`nvidia/nemotron-3.5-super-vl-120b-a12b`). FounderOS was used while building the checker. Cobra and ky were held
out, so the first column is the one to trust.

| | Held out (cobra, ky) | Development (FounderOS) |
|---|---|---|
| False statements caught | **33 of 40** | 20 of 20 |
| False statements passed as true | **2 of 40** | 0 of 20 |
| True statements confirmed | **38 of 40** | 19 of 20 |
| True statements called false | **0 of 40** | 0 of 20 |

The rest came back as "unproven". The median was 25 seconds and 12,663 tokens per statement, checked one at a time.

Two things to know about this run. Eight ky statements were first refused by the model provider's rate limit and
were asked again once the client waited longer; every other row is from the first pass. And one rule, about quotes
that skip lines, was added after a cobra sentence in the demo went wrong, so cobra is not perfectly unseen.
Every verdict with its reason: [`eval/results/claims.json`](eval/results/claims.json).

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

### The agent end to end

Measured on version 2 and not yet repeated on version 3: on the same 50 questions, 0.935 of answers cited a file
that holds the answer, with a median of 16.2 s. Version 3 also checks every statement in the answer, which takes
longer: minutes for a long answer on the live demo. Raw v2 rows: [`eval/results/agent.json`](eval/results/agent.json).

```bash
python -m eval.claims --api https://codeagent-app.vercel.app   # the statement benchmark; without --api, your own model
python -m eval.retrieval            # checks out the pinned repos into eval/.repos and runs every config
python -m eval.agent --embedder none  # end-to-end: answer file recall, citation validity and grounding (needs an LLM key)
python -m eval.agent --api https://codeagent-app.vercel.app  # the same, against a deployed server and its model
```

### Speed

`python -m eval.profile` samples the real code paths into [flame graphs](eval/results/profile.html) and
[ranks the slowest functions](eval/results/profile.md).

## Under the hood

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
- **Grounding.** Each citation is `valid` (the lines exist) and `grounded` (the agent was shown every one of them).
- **Safety.** Remote hosts are allow-listed, archives are extracted with path-traversal checks, secret
  files (`.env`, keys, credentials) are never indexed, and paths are resolved inside the repo root.

## HTTP API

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
| `POST /api/verify` | Check the statements in `text`; `/api/verify/stream` sends each verdict as it is ready |
| `POST /api/ask` | Full answer with citations, usage and latency |
| `POST /api/ask/stream` | The same as server-sent events: `repo`, `thought`, `tool_call`, `tool_result`, `answer`, `claims`, `verdict`, `done` |
| `POST /api/assess` | Static report as JSON, Markdown or SARIF |
| `GET /api/file` | Lines of one indexed file |

Callers can bring their own model key per request with `X-LLM-Provider`, `X-LLM-Key` and
`X-LLM-Model`; a caller's OpenAI key is only ever sent to api.openai.com. Set `CODEAGENT_API_KEY` to require a bearer token; `/api/ask` and `/api/verify` are rate limited per client.

Without a bearer token, a server that may read local folders answers only requests from the same machine. To open it to
others, set `CODEAGENT_API_KEY`, or `ALLOW_LOCAL_PATHS=0` as the Docker image does.

### Docker

```bash
docker build -t codeagent .
docker run -p 8000:8000 -e GEMINI_API_KEY=... codeagent
```

## Deploying the demo site

`site/` is a static page with a live demo that calls `/api/ask/stream` and `/api/verify/stream`. `api/index.py` serves the
FastAPI app as a Vercel Python function (see [`vercel.json`](vercel.json)). Set the model in the
project's environment variables, or let visitors bring their own key. The live demo uses NVIDIA:
`LLM_PROVIDER=openai`, `OPENAI_BASE_URL=https://integrate.api.nvidia.com/v1`,
`LLM_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b` and `OPENAI_API_KEY`. Pick a model that writes
`path:start-end` citations: several fast models answer well but cite nothing the checker can verify.

## Contributing

Labelled statements about a repo you know, new languages and wrong verdicts are the most useful things to send:
see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT

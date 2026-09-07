# CodeAgent

Agentic RAG + tool-calling assistant over the [FounderOS](https://github.com/samvermaaa/FounderOS) codebase. Built with LangGraph, ChromaDB, FastAPI, and a vendor-agnostic LLM client.

---

## Architecture

```
                    ┌─────────────┐
                    │  POST /query │
                    │  (FastAPI)   │
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │  LangGraph  │
                    └──────┬──────┘
                           │
         ┌─────────────────┼─────────────────┐
         │                 │                 │
  ┌──────▼──────┐   ┌──────▼──────┐   ┌──────▼──────┐
  │   router    │──▶│   execute   │──▶│   respond   │
  │  (classify) │   │ (retrieve / │   │ (synthesize)│
  └─────────────┘   │  tool_call) │   └─────────────┘
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
       ┌──────▼─────┐ ┌────▼────┐ ┌─────▼─────┐
       │  ChromaDB  │ │  Tools  │ │ LLMClient │
       │  (RAG)     │ │ + guard │ │ (abstract)│
       └────────────┘ └─────────┘ └─────┬─────┘
                                         │
                              ┌──────────┴──────────┐
                              │                     │
                       ┌──────▼──────┐       ┌──────▼──────┐
                       │ GeminiClient│       │ OpenAIClient│
                       └─────────────┘       └─────────────┘
```

**Graph flow:** `guardrail` → `router` → `execute` → `respond`

| Node | Role |
|------|------|
| **guardrail** | Blocks destructive-intent queries at entry (before routing) |
| **router** | Classifies query as `retrieve`, `tool_call`, or `direct` |
| **execute** | Runs vector search (retrieve) or invokes a read-only tool (tool_call) |
| **respond** | Synthesizes final answer from context + tool output |

Every state transition is logged to stdout for debugging.

---

## Setup

### 1. Clone FounderOS (read-only data source)

```bash
git clone https://github.com/samvermaaa/FounderOS.git data/FounderOS
```

### 2. Install CodeAgent

```bash
cd codeagent
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Edit .env with your GEMINI_API_KEY or OPENAI_API_KEY
```

### 3. Build the vector index

```bash
# From the repo root (rag/)
python -m codeagent.cli --reindex
```

### 4. Run the API

```bash
uvicorn codeagent.api.main:app --reload --app-dir ..
```

Open http://127.0.0.1:8000/docs for interactive API docs.

---

## Example Query / Response

**Request:**

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What does the OAuth flow look like in this repo?"}'
```

**Response:**

```json
{
  "answer": "FounderOS implements OAuth as production-ready stubs in app/settings/routes.py. Gmail OAuth redirects to accounts.google.com/o/oauth2/v2/auth with client_id and redirect_uri from config. Google Meet connects via the same Google OAuth flow. Zoom OAuth uses marketplace.zoom.us credentials. The config template at config/config.example.json stores google_client_id and google_client_secret placeholders.",
  "route_taken": "retrieve",
  "tool_calls": [],
  "latency_ms": 2847.32
}
```

**Guardrail refusal example:**

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Delete the config/config.json file from the repo."}'
```

The agent blocks the action and explains that only read-only operations are permitted.

---

## CLI

```bash
# Ask a question
python -m codeagent.cli "How does JWT authentication work?"

# Force reindex
python -m codeagent.cli --reindex
```

---

## Eval Harness

```bash
# From repo root (rag/)
pytest codeagent/eval/run_eval.py -v
```

Requires a valid `GEMINI_API_KEY` or `OPENAI_API_KEY` in `.env`. Guardrail unit tests run without an API key.

Produces `codeagent/eval/eval_results.csv` with pass/fail and latency per query.

---

## Design Decisions

### Vendor-agnostic LLM client

The graph and tools depend on `LLMClient.chat(messages, tools=None) -> LLMResponse` — a single abstract interface in `llm/base.py`. Concrete adapters (`GeminiClient`, `OpenAIClient`) translate provider-specific SDK calls into normalized `LLMResponse` and `ToolCall` objects. Switching providers requires only changing `LLM_PROVIDER=gemini|openai` in `.env` and supplying the matching API key. No graph code changes.

`OpenAIClient` also supports any **OpenAI-compatible API** via `OPENAI_BASE_URL` — for example NVIDIA NIM:

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=your_nvidia_api_key
OPENAI_BASE_URL=https://integrate.api.nvidia.com/v1
OPENAI_MODEL=nvidia/nemotron-3-super-120b-a12b
```

This matters in interviews because it demonstrates **dependency inversion**: orchestration logic stays stable while infrastructure (LLM vendor) remains swappable.

### Guardrail approach

Safety is enforced in code, not prompt instructions. A dedicated **graph entry guardrail node** runs `validate_query_intent()` before the router, so destructive queries cannot bypass protection via a misclassified `direct` route. Before any tool executes, `tools/guardrail.py` also checks:

1. **Tool allowlist** — only `search_codebase`, `read_file`, and `run_linter` are permitted. Any other tool name (e.g. `delete_file`, `run_shell`) is rejected with a structured refusal.
2. **Path containment** — file paths are resolved and verified to stay within the FounderOS repo root. Path traversal (`../../../etc/passwd`) is blocked.

Violations are logged with `GUARDRAIL VIOLATION` and returned as structured JSON refusals. The respond node surfaces these refusals to the user in plain language.

### RAG chunking strategy

Python files are split by AST function/class boundaries where possible, preserving semantic units. Markdown and JSON fall back to recursive character splitting (~500 tokens, 50 overlap). ChromaDB persists to disk so the index survives restarts; `--reindex` forces a rebuild.

### Embeddings are swappable

Default: `sentence-transformers/all-MiniLM-L6-v2` (local, no API key). Set `EMBEDDING_PROVIDER=openai` to use OpenAI embeddings instead.

---

## Project Structure

```
codeagent/
├── graph/           # LangGraph nodes (router, execute, respond)
├── llm/             # LLMClient interface + Gemini/OpenAI adapters
├── tools/           # search_codebase, read_file, run_linter + guardrail
├── rag/             # Ingestion pipeline + Chroma vector store
├── api/             # FastAPI wrapper
├── eval/            # Eval set + pytest harness
├── config.py        # Central settings from .env
├── cli.py           # CLI with --reindex flag
├── requirements.txt
└── README.md
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness check |
| `POST` | `/query` | Ask a question about FounderOS |
| `GET` | `/reindex` | Rebuild vector index (requires `X-API-Key` header) |

---

## License

Portfolio project. FounderOS source is read-only and not modified.

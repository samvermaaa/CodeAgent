# CodeAgent

Agentic RAG + tool-calling assistant over the [FounderOS](https://github.com/samvermaaa/FounderOS) codebase.

Built with LangGraph, ChromaDB, FastAPI, and a vendor-agnostic LLM client.

## Quick start

```bash
# 1. Clone FounderOS (read-only data source)
git clone https://github.com/samvermaaa/FounderOS.git data/FounderOS

# 2. Set up CodeAgent
cd codeagent
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                # Windows: copy .env.example .env
# Edit .env with your API keys

# 3. Build index and run
python -m codeagent.cli --reindex    # from repo root
uvicorn codeagent.api.main:app --reload --app-dir .

# 4. Eval
pytest codeagent/eval/run_eval.py -v
```

See [codeagent/README.md](codeagent/README.md) for architecture, API docs, and design decisions.

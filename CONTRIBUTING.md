# Contributing

Thanks for helping. Small, tested changes get merged fastest.

## Set up

```bash
git clone https://github.com/samvermaaa/CodeAgent && cd CodeAgent
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev,mcp,anthropic]"
pytest                                            # no network or API key needed
ruff check codeagent eval tests api
```

## Where things are

| Path | What it does |
|---|---|
| `codeagent/claims.py` | Splits Markdown into statements and their citations |
| `codeagent/verify.py` | Gathers evidence for a statement, judges it, proves the verdict |
| `codeagent/refs.py` | Finds calls, definitions and mentions with tree-sitter |
| `codeagent/tools.py` | The read-only tools the agent and the checker use |
| `codeagent/agent.py` | The question-answering loop and the repair step |
| `codeagent/index.py`, `chunking.py` | Index, BM25 and optional embeddings |
| `eval/` | Benchmarks and the profiler |

## Good first contributions

- **Label statements.** Add `eval/datasets/claims-<repo>.json` for a repo you know: true and false
  statements, each false one wrong in a single checkable way, with the lines that prove it.
- **Add a language.** Register its grammar in `chunking.py`, its node types in `refs.py`, and add a test.
- **Report a wrong verdict.** Use the issue template; a repo, a commit and one sentence are enough.

## Rules

- Every bug fix comes with a test that fails without it.
- A change to the checker's prompts or evidence comes with a run of `python -m eval.claims`. Tune on
  FounderOS only: cobra and ky are the held-out test.
- Numbers in the docs come from a script in `eval/`.
- Changes for speed come with `python -m eval.profile` before and after.

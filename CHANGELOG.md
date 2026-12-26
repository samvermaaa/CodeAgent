# Changelog

## 3.1.2

- The streams answer a request they finished before at once, after a `remembered` event with its age in seconds: same text,
  commit and model, every statement settled, and not made with a caller's own key.
- `assess` no longer builds embeddings, which took minutes on a large repo and were never used.
- `verify --static` checks every statement. It stopped after 60, so a broken reference late in a long README went unnoticed.
- Markdown link definitions (`[name]: https://...`) are no longer taken for statements.

## 3.1.1

- Anthropic works out of the box. Its package was an extra, which the hosted demo did not install.
- A model key that the provider refuses stops the check at once with a clear message, instead of leaving every statement
  unchecked.

## 3.1.0

- The site carries on when the connection drops: a returning page rejoins the check that is still running, and if that
  run is gone, only the statements without a verdict are checked again. `/api/ask/stream` and `/api/verify/stream` take
  `run` (a random id of 16 to 64 characters) and `/api/verify/stream` takes `skip` (ids already settled). Verdicts gain `unfinished`.
- Up to four statements are judged one per call, each verdict shown as soon as it is there.
- `/api/*/stream` sends a sign of life every two seconds, and the site notices a dead connection after eight.
- After a rate limit refusal all calls on that key wait together, and one tries first.

## 3.0.0

**Answers are checked, not only their citations.**

- `codeagent verify` checks what an AI answer, README or pull request says about a repo against its code.
  Also `POST /api/verify`, `/api/verify/stream`, the MCP tool `verify_answer` and a GitHub Action.
- `ask` checks its own answer the same way, and corrects statements the code contradicts before it finishes.
- A verdict counts only with a quote that is really in the repo, or a fact from the syntax tree. Comments and
  docstrings do not count as proof, and "contradicted" needs a second look with tools.
- `find_references` tells calls from imports, strings and comments.
- Benchmark of 120 labelled statements (`eval/claims.py`) and a profiler with flame graphs (`eval/profile.py`).

Changed

- **"Grounded" is stricter.** A citation is grounded only if the agent was shown every cited line. In v2 one
  overlapping line was enough, so v2 grounding numbers do not compare.
- API: `done` events and `/api/ask` responses gain `check` and `repaired`. Send `"verify": false` for the old behaviour.
- `codeagent serve` answers only the same machine unless `CODEAGENT_API_KEY` is set or `ALLOW_LOCAL_PATHS=0`.
- A `.env` in the current folder is no longer read. Use `~/.config/codeagent/.env` or environment variables.
- `X-LLM-Provider` and `X-LLM-Model` need the caller's own `X-LLM-Key`, unless the server has a bearer token.
- A repo over the size or file limits is refused with a message instead of being indexed in part.
- Behind your own proxy, set `CODEAGENT_TRUST_PROXY=1` to rate limit by `X-Forwarded-For`.

Fixed

- With `ALLOW_LOCAL_PATHS=0`, local folders indexed earlier could still be read through the API.
- `assess` printed short passwords in full. It could also run a `git.exe` lying in the examined folder on Windows.
- A slow regular expression in `grep` could hang the server. Searches now stop after five seconds.
- A refresh that failed could leave the index and the files out of step.
- Claude models lost their reasoning between tool calls.
- Two requests indexing at the same moment could crash with "the parser is already in use".
- Uncommitted edits in a local folder were not noticed.
- Clients could dodge the rate limit by sending their own `X-Forwarded-For`.
- An index built without embeddings was never upgraded when embeddings were turned on.
- File names with non-ASCII letters were skipped on Windows.
- A caller's OpenAI key could be sent to the server's own endpoint.
- Long answers could end in "network error" with no verdicts. The stream now says something every ten seconds, and
  verdicts appear as they finish.
- Half an emoji in a model's reply was a server error; one batch that failed cost all the other verdicts.
- `verify --static` missed broken references in source lists, headings and phrases that name a line in words.
- "Fails if `TOKEN` is not defined" was read as "`TOKEN` does not exist".
- A "File:" line was sometimes pinned on the wrong statement, which then looked miscited.
- Text in scripts without capital letters was judged as one long statement.
- `assess` did not see lint and type settings in `pyproject.toml`.

## 2.0.0

Tree-sitter chunking for seven languages, hybrid search, a LangGraph agent with checked citations, HTTP API,
MCP server, static `assess` report and a retrieval benchmark.

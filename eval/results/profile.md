# Where the time goes

Three pinned repos, BM25 only, no model calls. Flame graphs: `profile.html`.

| Step | Calls | Total ms | ms per call |
|---|---|---|---|
| Find references | 60 | 4,051 | 67.5 |
| Gather evidence for a statement | 121 | 2,673 | 22.1 |
| Build an index | 3 | 1,883 | 627.8 |
| First search (builds BM25) | 3 | 682 | 227.4 |
| grep | 12 | 489 | 40.7 |
| Check a folder for edits | 3 | 469 | 156.3 |
| Save it | 3 | 177 | 59.0 |
| Load a saved index | 3 | 170 | 56.6 |
| Search | 50 | 26 | 0.5 |

## Worst bottlenecks

| # | Function | Step | Own ms | Share of step |
|---|---|---|---|---|
| 1 | `refs.py:_parse` | Find references | 2,223 | 55% |
| 2 | `refs.py:occurrences` | Gather evidence for a statement | 1,760 | 66% |
| 3 | `chunking.py:__init__` | Build an index | 794 | 42% |
| 4 | `refs.py:_kind` | Find references | 720 | 18% |
| 5 | `index.py:warm` | Find references | 514 | 13% |
| 6 | `safety.py:resolve_inside` | grep | 462 | 95% |
| 7 | `refs.py:occurrences` | Find references | 459 | 11% |
| 8 | `sources.py:_git` | Build an index | 433 | 23% |
| 9 | `index.py:scores` | Gather evidence for a statement | 410 | 15% |
| 10 | `sources.py:_git` | Check a folder for edits | 408 | 87% |
| 11 | `chunking.py:_language` | Build an index | 224 | 12% |
| 12 | `index.py:tokenize` | First search (builds BM25) | 213 | 31% |
| 13 | `index.py:__init__` | First search (builds BM25) | 213 | 31% |
| 14 | `index.py:save_index` | Save it | 168 | 95% |
| 15 | `index.py:load_index` | Load a saved index | 164 | 97% |

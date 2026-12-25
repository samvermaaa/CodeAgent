# Where the time goes

Three pinned repos, BM25 only, no model calls. Flame graphs: `profile.html`.

| Step | Calls | Total ms | ms per call |
|---|---|---|---|
| Gather evidence for a statement | 121 | 1,662 | 13.7 |
| Build an index | 3 | 764 | 254.7 |
| Find references | 60 | 728 | 12.1 |
| Check a folder for edits | 3 | 265 | 88.3 |
| First search (builds BM25) | 3 | 184 | 61.3 |
| grep | 12 | 141 | 11.8 |
| Load a saved index | 3 | 133 | 44.4 |
| Save it | 3 | 71 | 23.8 |
| Search | 50 | 10 | 0.2 |

## Worst bottlenecks

| # | Function | Step | Own ms | Share of step |
|---|---|---|---|---|
| 1 | `refs.py:occurrences` | Gather evidence for a statement | 856 | 52% |
| 2 | `index.py:scores` | Gather evidence for a statement | 428 | 26% |
| 3 | `refs.py:_tree` | Find references | 404 | 55% |
| 4 | `chunking.py:__init__` | Build an index | 271 | 36% |
| 5 | `sources.py:_git` | Check a folder for edits | 243 | 92% |
| 6 | `index.py:warm` | Find references | 220 | 30% |
| 7 | `sources.py:_git` | Build an index | 208 | 27% |
| 8 | `chunking.py:_language` | Build an index | 161 | 21% |
| 9 | `tools.py:hit` | grep | 134 | 95% |
| 10 | `index.py:load_index` | Load a saved index | 128 | 96% |
| 11 | `refs.py:occurrences` | Find references | 80 | 11% |
| 12 | `refs.py:_tree` | Gather evidence for a statement | 76 | 5% |
| 13 | `chunking.py:split_lines` | Gather evidence for a statement | 76 | 5% |
| 14 | `index.py:save_index` | Save it | 65 | 91% |
| 15 | `index.py:__init__` | First search (builds BM25) | 64 | 35% |

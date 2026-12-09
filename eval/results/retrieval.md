# Retrieval benchmark (2026-12-08)

50 hand-labelled questions over 3 repos. File-level metrics: Hit@k = a gold file is among the top k distinct files returned; MRR@10 = mean reciprocal rank of the first gold file.

| Repo | Language | Commit | Questions |
|---|---|---|---|
| spf13/cobra | Go | `adbc881390` | 15 |
| samvermaaa/FounderOS | Python (Flask) | `96adc7bbcb` | 20 |
| sindresorhus/ky | TypeScript | `3541888878` | 15 |

## Overall

| Config | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|
| v1-baseline | 0.16 | 0.34 | 0.40 | 0.24 |
| bm25-no-prior | 0.28 | 0.80 | 0.92 | 0.47 |
| bm25 | 0.42 | 0.90 | 0.98 | 0.61 |
| dense-minilm | 0.64 | 0.94 | 0.98 | 0.78 |
| dense-bge | 0.64 | 0.96 | 0.98 | 0.78 |
| hybrid-bge-no-prior | 0.40 | 0.88 | 0.94 | 0.59 |
| hybrid-minilm | 0.66 | 0.96 | 0.98 | 0.80 |
| hybrid-bge | 0.62 | 0.96 | 1.00 | 0.76 |

## Per repo (Hit@5 / MRR@10, avg query ms)

| Config | cobra | founderos | ky |
|---|---|---|---|
| v1-baseline | 0.00 / 0.00 (22.8 ms) | 0.85 / 0.60 (14.3 ms) | 0.00 / 0.00 (14.0 ms) |
| bm25-no-prior | 0.93 / 0.55 (0.2 ms) | 0.85 / 0.55 (0.2 ms) | 0.60 / 0.27 (0.4 ms) |
| bm25 | 1.00 / 0.74 (0.4 ms) | 0.90 / 0.60 (0.3 ms) | 0.80 / 0.49 (0.6 ms) |
| dense-minilm | 1.00 / 0.84 (20.3 ms) | 0.90 / 0.75 (23.7 ms) | 0.93 / 0.76 (26.1 ms) |
| dense-bge | 1.00 / 0.88 (31.4 ms) | 1.00 / 0.75 (29.9 ms) | 0.87 / 0.71 (40.5 ms) |
| hybrid-bge-no-prior | 0.93 / 0.62 (24.4 ms) | 0.95 / 0.72 (24.5 ms) | 0.73 / 0.38 (27.1 ms) |
| hybrid-minilm | 1.00 / 0.92 (15.0 ms) | 0.95 / 0.81 (14.8 ms) | 0.93 / 0.66 (16.3 ms) |
| hybrid-bge | 1.00 / 0.87 (25.2 ms) | 0.95 / 0.76 (23.0 ms) | 0.93 / 0.65 (28.7 ms) |

Machine: Windows-11-10.0.26300-SP0 (CPU). Reproduce: `python -m eval.retrieval`.

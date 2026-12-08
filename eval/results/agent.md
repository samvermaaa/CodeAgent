# Agent benchmark

50 questions · model `gemini:gemini-3.5-flash-lite` · retrieval `none (BM25)` · max 6 tool rounds · 2026-12-08

| Metric | Value |
|---|---|
| Answer cites a gold file | 0.935 |
| Answers with ≥1 citation | 1.0 |
| Citations that exist (file + line range) | 0.997 |
| Citations grounded in lines the agent read | 0.992 |
| Avg tool rounds | 3.8 |
| Avg LLM calls | 4.8 |
| Avg input tokens | 22036 |
| Avg output tokens | 574 |
| Latency p50 (s) | 41.71 |
| Latency p95 (s) | 165.72 |
| Errors | 4 |

Reproduce: `python -m eval.agent`.

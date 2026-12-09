# Agent benchmark

50 questions · model `openai:nvidia/nemotron-3.5-super-vl-120b-a12b via https://codeagent-self.vercel.app` · retrieval `none (BM25)` · max 6 tool rounds · 2026-12-09

| Metric | Value |
|---|---|
| Answer cites a gold file | 0.935 |
| Answers with ≥1 citation | 0.957 |
| Citations that exist (file + line range) | 0.97 |
| Citations grounded in lines the agent read | 0.968 |
| Avg tool rounds | 3.17 |
| Avg LLM calls | 4.17 |
| Avg input tokens | 33221 |
| Avg output tokens | 1422 |
| Latency p50 (s) | 16.24 |
| Latency p95 (s) | 43.96 |
| Errors | 4 |

Reproduce: `python -m eval.agent`.

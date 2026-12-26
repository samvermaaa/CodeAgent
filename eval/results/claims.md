# Claim-check benchmark

model `openai:nvidia/nemotron-3.5-super-vl-120b-a12b via https://codeagent-app.vercel.app` · 2026-12-26 · the rest are 'unproven'

| Metric | held out (cobra, ky) | development (FounderOS) | all |
|---|---|---|---|
| Statements | 80 | 40 | 120 |
| Judged | 80 | 40 | 120 |
| False statements caught | 0.825 | 1.0 | 0.883 |
| False statements passed as true | 0.05 | 0.0 | 0.033 |
| True statements confirmed | 0.95 | 0.95 | 0.95 |
| True statements wrongly called false | 0.0 | 0.0 | 0.0 |
| When it says false, it is false | 1.0 | 1.0 | 1.0 |

False statements caught, by kind of mistake:

| Kind | Caught |
|---|---|
| behaviour | 8/9 |
| caller | 6/7 |
| comment | 5/7 |
| condition | 12/12 |
| count | 6/7 |
| default | 7/8 |
| entity | 3/4 |
| order | 6/6 |

Median 25.3 s and 12,663 tokens per statement, checked one at a time.

Reproduce: `python -m eval.claims`.

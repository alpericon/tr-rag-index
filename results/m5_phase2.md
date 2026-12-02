# M5 Phase 2 (test): answer accuracy end to end

500 questions (stratified by category), generator Qwen3-4B-AWQ on the budgeted 512-token context; judge and settings in the generation meta files. Unparsable verdicts count as wrong.

| Pipeline | Definition | **judge** | judge FACT | judge INTERP | unparsable | contains (eligible) | token-F1 | not found |
|---|---|---|---|---|---|---|---|---|
| B0 | fixed-512 / e5 | **50.6** | 66.0 | 35.2 | 1 | 38.4 (125) | 40.32 | 23.0 |
| P1 | struct-256 / e5+rerank:BAAI/bge-reranker-v2-m3 | **55.0** | 74.4 | 35.6 | 0 | 49.6 (125) | 44.63 | 17.0 |
| P2 | struct-256 / hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3 | **56.2** | 75.2 | 37.2 | 0 | 48.8 (125) | 44.66 | 17.2 |
| P3 | struct-256 / hybrid:ctx-bm25-lemma+ctx-e5+rerank:BAAI/bge-reranker-v2-m3 | **57.2** | 76.4 | 38.0 | 0 | 48.8 (125) | 44.82 | 16.8 |

## Paired judge accuracy, P1–P3 vs B0 (Holm within this table)

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|---|
| P1 | B0 | 500 | 77 | 55 | +4.40 | [-0.20, +9.00] | 0.0672 | 0.0672 | anlamlı değil |
| P2 | B0 | 500 | 80 | 52 | +5.60 | [+1.00, +10.00] | 0.0184 | 0.0369 | önerilir |
| P3 | B0 | 500 | 80 | 47 | +6.60 | [+2.20, +11.00] | 0.0043 | 0.0130 | önerilir |

## Paired judge accuracy, P3 vs P2 (Holm within this table)

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|---|
| P3 | P2 | 500 | 10 | 5 | +1.00 | [-0.40, +2.60] | 0.3018 | 0.3018 | anlamlı değil |

## Judge vs hand labels

100 answers: agreement 87.0%, Cohen's kappa 0.729. Pre-registered threshold 80%: **reliable**.

| Pipeline | n | human-correct % | judge-correct % |
|---|---|---|---|
| B0 | 25 | 56.0 | 48.0 |
| P1 | 25 | 80.0 | 68.0 |
| P2 | 25 | 60.0 | 60.0 |
| P3 | 25 | 56.0 | 56.0 |

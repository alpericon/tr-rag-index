# M5 test run on D1 (one-shot)

Test: 4463 questions; answer@512 eligible: 1275. Corpus: D1, all 2,790 documents.
Decision rule (design §4, pre-registered in PLAN-M5): recommended iff Δ ≥ +2 points and Holm p < 0.05.
All conclusions are for D1 only; D2 follows in M5b. Run commit: see `results/m5/TEST_RUN.json`.

## Primary claims (the dev selections on test)

| RQ | Candidate | Reference | Metric | Δ (points) | 95% CI | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|
| rq1-bm25-raw | struct-256 / bm25-raw | ragturk / bm25-raw | answer@512 | +0.94 | [-0.47, +2.43] | 0.9632 | anlamlı değil |
| rq1-bge-m3 | struct-256 / bge-m3 | ragturk / bge-m3 | answer@512 | +0.71 | [-0.55, +1.96] | 0.6422 | anlamlı değil |
| rq2 | bm25-lemma | bm25-raw | hit@512 | +4.37 | [+3.36, +5.40] | 0.0000 | önerilir |
| rq3 | intfloat/multilingual-e5-large | bge-m3 | hit@512 | +1.23 | [+0.40, +2.06] | 0.0050 | anlamlı, eşiğin altında |
| rq5 | intfloat/multilingual-e5-large+rerank:BAAI/bge-reranker-v2-m3 | intfloat/multilingual-e5-large | hit@512 | +3.52 | [+2.64, +4.39] | 0.0000 | önerilir |
| rq4-pipeline | hybrid:ctx-bm25-lemma+ctx-e5+rerank:BAAI/bge-reranker-v2-m3 | hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3 | hit@512 | +0.43 | [+0.16, +0.72] | 0.0086 | anlamlı, eşiğin altında |
| rq4-components | ctx-bm25-lemma | bm25-lemma | hit@512 | +8.20 | [+7.15, +9.21] | 0.0000 | önerilir |

### rq1-bm25-raw: paired answer@512 (Holm within this table)

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|---|
| fixed-128 / bm25-raw | ragturk / bm25-raw | 1275 | 64 | 115 | -4.00 | [-6.04, -1.88] | 0.0002 | 0.0010 | zarar veriyor |
| fixed-256 / bm25-raw | ragturk / bm25-raw | 1275 | 60 | 54 | +0.47 | [-1.18, +2.12] | 0.6398 | 1.0000 | anlamlı değil |
| fixed-512 / bm25-raw | ragturk / bm25-raw | 1275 | 52 | 61 | -0.71 | [-2.27, +0.94] | 0.4519 | 1.0000 | anlamlı değil |
| fixed-1024 / bm25-raw | ragturk / bm25-raw | 1275 | 62 | 155 | -7.29 | [-9.49, -5.10] | 0.0000 | 0.0000 | zarar veriyor |
| fixed-256-o64 / bm25-raw | ragturk / bm25-raw | 1275 | 63 | 39 | +1.88 | [+0.31, +3.45] | 0.0223 | 0.1115 | anlamlı değil |
| struct-256 / bm25-raw | ragturk / bm25-raw | 1275 | 50 | 38 | +0.94 | [-0.47, +2.43] | 0.2408 | 0.9632 | anlamlı değil |
| struct-512 / bm25-raw | ragturk / bm25-raw | 1275 | 26 | 34 | -0.63 | [-1.80, +0.55] | 0.3663 | 1.0000 | anlamlı değil |

### rq1-bge-m3: paired answer@512 (Holm within this table)

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|---|
| fixed-128 / bge-m3 | ragturk / bge-m3 | 1275 | 51 | 115 | -5.02 | [-6.98, -3.06] | 0.0000 | 0.0000 | zarar veriyor |
| fixed-256 / bge-m3 | ragturk / bge-m3 | 1275 | 32 | 115 | -6.51 | [-8.31, -4.71] | 0.0000 | 0.0000 | zarar veriyor |
| fixed-512 / bge-m3 | ragturk / bge-m3 | 1275 | 16 | 209 | -15.14 | [-17.25, -13.02] | 0.0000 | 0.0000 | zarar veriyor |
| fixed-1024 / bge-m3 | ragturk / bge-m3 | 1275 | 18 | 271 | -19.84 | [-22.20, -17.49] | 0.0000 | 0.0000 | zarar veriyor |
| fixed-256-o64 / bge-m3 | ragturk / bge-m3 | 1275 | 39 | 93 | -4.24 | [-5.96, -2.51] | 0.0000 | 0.0000 | zarar veriyor |
| struct-256 / bge-m3 | ragturk / bge-m3 | 1275 | 37 | 28 | +0.71 | [-0.55, +1.96] | 0.3211 | 0.6422 | anlamlı değil |
| struct-512 / bge-m3 | ragturk / bge-m3 | 1275 | 13 | 19 | -0.47 | [-1.33, +0.39] | 0.3771 | 0.6422 | anlamlı değil |

### rq2: paired hit@512 (Holm within this table)

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|---|
| bm25-stem | bm25-raw | 4463 | 273 | 147 | +2.82 | [+1.90, +3.72] | 0.0000 | 0.0000 | önerilir |
| bm25-lemma | bm25-raw | 4463 | 366 | 171 | +4.37 | [+3.36, +5.40] | 0.0000 | 0.0000 | önerilir |
| hybrid:bm25-raw+bge-m3 | bm25-raw | 4463 | 567 | 42 | +11.76 | [+10.73, +12.82] | 0.0000 | 0.0000 | önerilir |
| hybrid:bm25-stem+bge-m3 | bm25-raw | 4463 | 648 | 73 | +12.88 | [+11.76, +14.00] | 0.0000 | 0.0000 | önerilir |
| hybrid:bm25-lemma+bge-m3 | bm25-raw | 4463 | 684 | 73 | +13.69 | [+12.53, +14.86] | 0.0000 | 0.0000 | önerilir |

### rq3: paired hit@512 (Holm within this table)

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|---|
| intfloat/multilingual-e5-large | bge-m3 | 4463 | 213 | 158 | +1.23 | [+0.40, +2.06] | 0.0050 | 0.0050 | anlamlı, eşiğin altında |
| Qwen/Qwen3-Embedding-0.6B | bge-m3 | 4463 | 159 | 407 | -5.56 | [-6.61, -4.55] | 0.0000 | 0.0000 | zarar veriyor |
| newmindai/Mursit-Large-TR-Retrieval | bge-m3 | 4463 | 145 | 554 | -9.16 | [-10.28, -8.04] | 0.0000 | 0.0000 | zarar veriyor |
| trmteb/turkish-embedding-model | bge-m3 | 4463 | 129 | 985 | -19.18 | [-20.55, -17.86] | 0.0000 | 0.0000 | zarar veriyor |

### rq3-hybrid: paired hit@512 (Holm within this table)

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|---|
| hybrid:bm25-lemma+intfloat/multilingual-e5-large | intfloat/multilingual-e5-large | 4463 | 177 | 310 | -2.98 | [-3.94, -2.04] | 0.0000 | 0.0000 | zarar veriyor |

### rq3-hybrid: paired answer@512 (Holm within this table)

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|---|
| hybrid:bm25-lemma+intfloat/multilingual-e5-large | intfloat/multilingual-e5-large | 1275 | 30 | 20 | +0.78 | [-0.31, +1.88] | 0.2026 | 0.2026 | anlamlı değil |

### rq5: paired hit@512 (Holm within this table)

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|---|
| intfloat/multilingual-e5-large+rerank:cross-encoder/ms-marco-MiniLM-L12-v2 | intfloat/multilingual-e5-large | 4463 | 144 | 816 | -15.06 | [-16.36, -13.78] | 0.0000 | 0.0000 | zarar veriyor |
| intfloat/multilingual-e5-large+rerank:BAAI/bge-reranker-v2-m3 | intfloat/multilingual-e5-large | 4463 | 281 | 124 | +3.52 | [+2.64, +4.39] | 0.0000 | 0.0000 | önerilir |
| intfloat/multilingual-e5-large+rerank:Qwen/Qwen3-Reranker-0.6B | intfloat/multilingual-e5-large | 4463 | 256 | 188 | +1.52 | [+0.60, +2.44] | 0.0014 | 0.0014 | anlamlı, eşiğin altında |
| intfloat/multilingual-e5-large+rerank:seroe/bge-reranker-v2-m3-turkish-triplet | intfloat/multilingual-e5-large | 4463 | 271 | 125 | +3.27 | [+2.42, +4.15] | 0.0000 | 0.0000 | önerilir |
| intfloat/multilingual-e5-large+rerank:seroe/Qwen3-Reranker-0.6B-turkish-triplet | intfloat/multilingual-e5-large | 4463 | 55 | 2064 | -45.01 | [-46.56, -43.49] | 0.0000 | 0.0000 | zarar veriyor |
| hybrid:bm25-lemma+intfloat/multilingual-e5-large+rerank:BAAI/bge-reranker-v2-m3 | intfloat/multilingual-e5-large | 4463 | 292 | 128 | +3.67 | [+2.80, +4.57] | 0.0000 | 0.0000 | önerilir |

### rq5: paired answer@512 (Holm within this table)

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|---|
| intfloat/multilingual-e5-large+rerank:cross-encoder/ms-marco-MiniLM-L12-v2 | intfloat/multilingual-e5-large | 1275 | 27 | 78 | -4.00 | [-5.57, -2.43] | 0.0000 | 0.0000 | zarar veriyor |
| intfloat/multilingual-e5-large+rerank:BAAI/bge-reranker-v2-m3 | intfloat/multilingual-e5-large | 1275 | 55 | 2 | +4.16 | [+3.06, +5.33] | 0.0000 | 0.0000 | önerilir |
| intfloat/multilingual-e5-large+rerank:Qwen/Qwen3-Reranker-0.6B | intfloat/multilingual-e5-large | 1275 | 50 | 7 | +3.37 | [+2.27, +4.55] | 0.0000 | 0.0000 | önerilir |
| intfloat/multilingual-e5-large+rerank:seroe/bge-reranker-v2-m3-turkish-triplet | intfloat/multilingual-e5-large | 1275 | 55 | 3 | +4.08 | [+2.98, +5.25] | 0.0000 | 0.0000 | önerilir |
| intfloat/multilingual-e5-large+rerank:seroe/Qwen3-Reranker-0.6B-turkish-triplet | intfloat/multilingual-e5-large | 1275 | 18 | 406 | -30.43 | [-33.18, -27.76] | 0.0000 | 0.0000 | zarar veriyor |
| hybrid:bm25-lemma+intfloat/multilingual-e5-large+rerank:BAAI/bge-reranker-v2-m3 | intfloat/multilingual-e5-large | 1275 | 62 | 2 | +4.71 | [+3.53, +5.96] | 0.0000 | 0.0000 | önerilir |

### rq4-components: paired hit@512 (Holm within this table)

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|---|
| ctx-bm25-lemma | bm25-lemma | 4463 | 478 | 112 | +8.20 | [+7.15, +9.21] | 0.0000 | 0.0000 | önerilir |
| ctx-e5 | e5 | 4463 | 267 | 272 | -0.11 | [-1.14, +0.92] | 0.8632 | 0.8632 | anlamlı değil |
| hybrid:ctx-bm25-lemma+ctx-e5 | hybrid:bm25-lemma+e5 | 4463 | 348 | 179 | +3.79 | [+2.78, +4.79] | 0.0000 | 0.0000 | önerilir |
| late-e5 | e5 | 4463 | 454 | 327 | +2.85 | [+1.64, +4.10] | 0.0000 | 0.0000 | önerilir |
| late-e5 | naive-mean-e5 | 4463 | 452 | 327 | +2.80 | [+1.59, +4.06] | 0.0000 | 0.0000 | önerilir |
| late-bge-m3 | naive-mean-bge-m3 | 4463 | 163 | 1954 | -40.13 | [-41.74, -38.52] | 0.0000 | 0.0000 | zarar veriyor |
| late-bge-m3 | bge-m3 | 4463 | 117 | 2132 | -45.15 | [-46.74, -43.56] | 0.0000 | 0.0000 | zarar veriyor |
| naive-mean-bge-m3 | bge-m3 | 4463 | 96 | 320 | -5.02 | [-5.92, -4.15] | 0.0000 | 0.0000 | zarar veriyor |

### rq4-components: paired answer@512 (Holm within this table)

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|---|
| ctx-bm25-lemma | bm25-lemma | 1275 | 54 | 16 | +2.98 | [+1.73, +4.31] | 0.0000 | 0.0000 | önerilir |
| ctx-e5 | e5 | 1275 | 35 | 59 | -1.88 | [-3.37, -0.39] | 0.0172 | 0.0344 | anlamlı, eşiğin altında |
| hybrid:ctx-bm25-lemma+ctx-e5 | hybrid:bm25-lemma+e5 | 1275 | 30 | 28 | +0.16 | [-1.02, +1.33] | 0.8957 | 0.8957 | anlamlı değil |
| late-e5 | e5 | 1275 | 29 | 183 | -12.08 | [-14.20, -9.96] | 0.0000 | 0.0000 | zarar veriyor |
| late-e5 | naive-mean-e5 | 1275 | 29 | 183 | -12.08 | [-14.20, -9.96] | 0.0000 | 0.0000 | zarar veriyor |
| late-bge-m3 | naive-mean-bge-m3 | 1275 | 5 | 699 | -54.43 | [-57.25, -51.61] | 0.0000 | 0.0000 | zarar veriyor |
| late-bge-m3 | bge-m3 | 1275 | 6 | 735 | -57.18 | [-60.00, -54.35] | 0.0000 | 0.0000 | zarar veriyor |
| naive-mean-bge-m3 | bge-m3 | 1275 | 10 | 45 | -2.75 | [-3.92, -1.65] | 0.0000 | 0.0000 | zarar veriyor |

### rq4-pipeline: paired hit@512 (Holm within this table)

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|---|
| hybrid:ctx-bm25-lemma+ctx-e5+rerank:BAAI/bge-reranker-v2-m3 | hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3 | 4463 | 30 | 11 | +0.43 | [+0.16, +0.72] | 0.0043 | 0.0086 | anlamlı, eşiğin altında |
| hybrid:bm25-lemma+late-e5+rerank:BAAI/bge-reranker-v2-m3 | hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3 | 4463 | 30 | 10 | +0.45 | [+0.18, +0.74] | 0.0022 | 0.0067 | anlamlı, eşiğin altında |
| hybrid:ctx-bm25-lemma+late-e5+rerank:BAAI/bge-reranker-v2-m3 | hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3 | 4463 | 31 | 9 | +0.49 | [+0.22, +0.78] | 0.0007 | 0.0027 | anlamlı, eşiğin altında |
| hybrid:ctx-bm25-lemma+ctx-e5+rerank-ctx:BAAI/bge-reranker-v2-m3 | hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3 | 4463 | 242 | 184 | +1.30 | [+0.40, +2.22] | 0.0057 | 0.0086 | anlamlı, eşiğin altında |

### rq4-pipeline: paired answer@512 (Holm within this table)

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|---|
| hybrid:ctx-bm25-lemma+ctx-e5+rerank:BAAI/bge-reranker-v2-m3 | hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3 | 1275 | 2 | 4 | -0.16 | [-0.55, +0.24] | 0.6875 | 1.0000 | anlamlı değil |
| hybrid:bm25-lemma+late-e5+rerank:BAAI/bge-reranker-v2-m3 | hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3 | 1275 | 1 | 7 | -0.47 | [-0.94, -0.08] | 0.0703 | 0.2812 | anlamlı değil |
| hybrid:ctx-bm25-lemma+late-e5+rerank:BAAI/bge-reranker-v2-m3 | hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3 | 1275 | 2 | 4 | -0.16 | [-0.55, +0.24] | 0.6875 | 1.0000 | anlamlı değil |
| hybrid:ctx-bm25-lemma+ctx-e5+rerank-ctx:BAAI/bge-reranker-v2-m3 | hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3 | 1275 | 8 | 17 | -0.71 | [-1.49, +0.08] | 0.1078 | 0.3233 | anlamlı değil |

## Runs

### RQ1 chunking

| Chunking | Retriever | **hit@512** | answer@512 | answer, single occ. | hit FACT | hit INTERP | nDCG@10 | MRR | hit@1024 | answer@1024 |
|---|---|---|---|---|---|---|---|---|---|---|
| fixed-1024 | bge-m3 | **85.28** | 72.71 | 73.06 | 74.33 | 97.7 | 0.9301 | 0.924 | 90.5 | 80.86 |
| fixed-1024 | bm25-raw | **85.82** | 80.94 | 81.07 | 78.84 | 93.74 | 0.9551 | 0.9485 | 93.1 | 92.08 |
| fixed-1024 | random-corpus | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0004 | 0.0006 | 0.0 | 0.0 |
| fixed-1024 | random-doc | **71.1** | 70.51 | 70.67 | 67.75 | 74.89 | 0.8722 | 0.8323 | 83.69 | 84.78 |
| fixed-128 | bge-m3 | **64.19** | 87.53 | 87.47 | 60.62 | 68.24 | 0.7231 | 0.9421 | 78.96 | 91.06 |
| fixed-128 | bm25-raw | **40.78** | 84.24 | 83.72 | 42.28 | 39.07 | 0.5779 | 0.8779 | 54.4 | 88.31 |
| fixed-128 | random-corpus | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0002 | 0.0005 | 0.0 | 0.08 |
| fixed-128 | random-doc | **52.9** | 52.16 | 50.72 | 52.66 | 53.18 | 0.6256 | 0.6597 | 81.07 | 81.1 |
| fixed-256-o64 | bge-m3 | **82.86** | 88.31 | 88.75 | 84.32 | 81.21 | 0.8364 | 0.9446 | 92.29 | 91.37 |
| fixed-256-o64 | bm25-raw | **73.56** | 90.12 | 89.51 | 80.61 | 65.57 | 0.7437 | 0.9091 | 84.27 | 93.8 |
| fixed-256-o64 | random-corpus | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0003 | 0.0 | 0.0 |
| fixed-256-o64 | random-doc | **51.65** | 48.24 | 47.23 | 53.25 | 49.83 | 0.681 | 0.709 | 78.76 | 74.59 |
| fixed-256 | bge-m3 | **80.06** | 86.04 | 85.76 | 78.71 | 81.59 | 0.8527 | 0.9404 | 89.81 | 90.75 |
| fixed-256 | bm25-raw | **69.28** | 88.71 | 88.06 | 74.33 | 63.56 | 0.7701 | 0.9093 | 80.64 | 92.55 |
| fixed-256 | random-corpus | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0002 | 0.0007 | 0.0 | 0.0 |
| fixed-256 | random-doc | **53.98** | 54.59 | 53.45 | 54.43 | 53.47 | 0.6904 | 0.6987 | 80.42 | 79.76 |
| fixed-512 | bge-m3 | **84.38** | 77.41 | 77.49 | 78.41 | 91.15 | 0.9088 | 0.9274 | 91.8 | 84.31 |
| fixed-512 | bm25-raw | **83.37** | 87.53 | 87.55 | 82.42 | 84.46 | 0.899 | 0.9278 | 92.25 | 93.8 |
| fixed-512 | random-corpus | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0002 | 0.0005 | 0.0 | 0.0 |
| fixed-512 | random-doc | **57.2** | 56.47 | 56.01 | 56.62 | 57.87 | 0.7497 | 0.7362 | 80.24 | 80.71 |
| ragturk | bge-m3 | **86.85** | 92.55 | 92.75 | 91.78 | 81.25 | 0.856 | 0.9455 | 94.33 | 95.61 |
| ragturk | bm25-raw | **75.8** | 88.24 | 88.15 | 85.41 | 64.9 | 0.751 | 0.8702 | 85.53 | 92.55 |
| ragturk | random-corpus | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0001 | 0.0005 | 0.02 | 0.0 |
| ragturk | random-doc | **54.4** | 55.29 | 54.73 | 54.09 | 54.76 | 0.5949 | 0.601 | 79.05 | 80.55 |
| struct-256 | bge-m3 | **82.63** | 93.25 | 93.27 | 87.82 | 76.76 | 0.8103 | 0.9438 | 91.04 | 95.22 |
| struct-256 | bm25-raw | **66.93** | 89.18 | 88.92 | 79.72 | 52.42 | 0.6704 | 0.8545 | 77.44 | 92.55 |
| struct-256 | random-corpus | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0002 | 0.0 | 0.0 |
| struct-256 | random-doc | **53.89** | 56.0 | 55.07 | 54.68 | 52.99 | 0.5343 | 0.5285 | 80.82 | 80.63 |
| struct-512 | bge-m3 | **87.52** | 92.08 | 92.33 | 91.32 | 83.21 | 0.8812 | 0.9415 | 94.02 | 95.22 |
| struct-512 | bm25-raw | **75.94** | 87.61 | 87.47 | 83.98 | 66.81 | 0.7719 | 0.8523 | 84.92 | 92.31 |
| struct-512 | random-corpus | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0001 | 0.0 | 0.0 |
| struct-512 | random-doc | **57.88** | 62.51 | 62.49 | 59.61 | 55.91 | 0.5435 | 0.4858 | 81.34 | 84.47 |

### RQ2 sparse

| Chunking | Retriever | **hit@512** | answer@512 | answer, single occ. | hit FACT | hit INTERP | nDCG@10 | MRR | hit@1024 | answer@1024 |
|---|---|---|---|---|---|---|---|---|---|---|
| struct-256 | bm25-lemma | **71.3** | 89.33 | 89.17 | 81.16 | 60.11 | 0.7107 | 0.8846 | 80.53 | 93.02 |
| struct-256 | bm25-raw | **66.93** | 89.18 | 88.92 | 79.72 | 52.42 | 0.6704 | 0.8545 | 77.44 | 92.55 |
| struct-256 | bm25-stem | **69.75** | 89.25 | 89.0 | 80.78 | 57.25 | 0.7005 | 0.8758 | 80.01 | 92.16 |
| struct-256 | hybrid:bm25-lemma+bge-m3 | **80.62** | 93.57 | 93.44 | 87.35 | 72.98 | 0.7886 | 0.9368 | 89.16 | 95.84 |
| struct-256 | hybrid:bm25-raw+bge-m3 | **78.69** | 93.65 | 93.35 | 86.51 | 69.82 | 0.7772 | 0.932 | 88.44 | 96.39 |
| struct-256 | hybrid:bm25-stem+bge-m3 | **79.81** | 93.18 | 93.09 | 86.93 | 71.74 | 0.7835 | 0.9347 | 88.95 | 96.08 |
| struct-256 | random-corpus | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0002 | 0.0 | 0.0 |
| struct-256 | random-doc | **53.89** | 56.0 | 55.07 | 54.68 | 52.99 | 0.5343 | 0.5285 | 80.82 | 80.63 |

### RQ3 dense

| Chunking | Retriever | **hit@512** | answer@512 | answer, single occ. | hit FACT | hit INTERP | nDCG@10 | MRR | hit@1024 | answer@1024 |
|---|---|---|---|---|---|---|---|---|---|---|
| struct-256 | Qwen/Qwen3-Embedding-0.6B | **77.08** | 86.9 | 86.96 | 82.17 | 71.31 | 0.7628 | 0.9118 | 86.51 | 90.59 |
| struct-256 | bge-m3 | **82.63** | 93.25 | 93.27 | 87.82 | 76.76 | 0.8103 | 0.9438 | 91.04 | 95.22 |
| struct-256 | bm25-lemma | **71.3** | 89.33 | 89.17 | 81.16 | 60.11 | 0.7107 | 0.8846 | 80.53 | 93.02 |
| struct-256 | hybrid:bm25-lemma+intfloat/multilingual-e5-large | **80.89** | 93.73 | 93.61 | 86.72 | 74.27 | 0.7923 | 0.9362 | 89.83 | 95.61 |
| struct-256 | intfloat/multilingual-e5-large | **83.87** | 92.94 | 92.92 | 87.98 | 79.2 | 0.8183 | 0.9423 | 92.0 | 95.14 |
| struct-256 | newmindai/Mursit-Large-TR-Retrieval | **73.47** | 83.53 | 83.46 | 77.61 | 68.77 | 0.7328 | 0.8781 | 84.54 | 87.61 |
| struct-256 | trmteb/turkish-embedding-model | **63.46** | 69.8 | 70.16 | 66.1 | 60.45 | 0.6502 | 0.7623 | 77.95 | 77.65 |

### RQ5 rerankers

| Chunking | Retriever | **hit@512** | answer@512 | answer, single occ. | hit FACT | hit INTERP | nDCG@10 | MRR | hit@1024 | answer@1024 |
|---|---|---|---|---|---|---|---|---|---|---|
| struct-256 | hybrid:bm25-lemma+intfloat/multilingual-e5-large+rerank:BAAI/bge-reranker-v2-m3 | **87.54** | 97.65 | 97.7 | 90.94 | 83.69 | 0.8489 | 0.9749 | 93.97 | 98.27 |
| struct-256 | intfloat/multilingual-e5-large | **83.87** | 92.94 | 92.92 | 87.98 | 79.2 | 0.8183 | 0.9423 | 92.0 | 95.14 |
| struct-256 | intfloat/multilingual-e5-large+rerank:BAAI/bge-reranker-v2-m3 | **87.39** | 97.1 | 97.1 | 90.56 | 83.79 | 0.8468 | 0.973 | 93.7 | 97.73 |
| struct-256 | intfloat/multilingual-e5-large+rerank:Qwen/Qwen3-Reranker-0.6B | **85.39** | 96.31 | 96.33 | 89.67 | 80.54 | 0.8215 | 0.9623 | 92.31 | 97.02 |
| struct-256 | intfloat/multilingual-e5-large+rerank:cross-encoder/ms-marco-MiniLM-L12-v2 | **68.81** | 88.94 | 89.26 | 80.48 | 55.57 | 0.723 | 0.9007 | 81.47 | 93.02 |
| struct-256 | intfloat/multilingual-e5-large+rerank:seroe/Qwen3-Reranker-0.6B-turkish-triplet | **38.85** | 62.51 | 61.64 | 53.75 | 21.95 | 0.4628 | 0.5772 | 58.03 | 76.0 |
| struct-256 | intfloat/multilingual-e5-large+rerank:seroe/bge-reranker-v2-m3-turkish-triplet | **87.14** | 97.02 | 97.02 | 90.3 | 83.55 | 0.848 | 0.9705 | 93.55 | 97.57 |

### RQ4 contextual

| Chunking | Retriever | **hit@512** | answer@512 | answer, single occ. | hit FACT | hit INTERP | nDCG@10 | MRR | hit@1024 | answer@1024 |
|---|---|---|---|---|---|---|---|---|---|---|
| struct-256 | bm25-lemma | **71.32** | 89.33 | 89.17 | 81.16 | 60.16 | 0.7107 | 0.8846 | 80.53 | 93.02 |
| struct-256 | ctx-bm25-lemma | **79.52** | 92.31 | 92.24 | 85.12 | 73.17 | 0.7711 | 0.8996 | 89.98 | 95.53 |
| struct-256 | ctx-e5 | **83.76** | 91.06 | 91.3 | 86.42 | 80.73 | 0.8201 | 0.9106 | 93.41 | 94.27 |
| struct-256 | e5 | **83.87** | 92.94 | 92.92 | 87.98 | 79.2 | 0.8183 | 0.9423 | 92.0 | 95.14 |
| struct-256 | hybrid:bm25-lemma+e5 | **80.89** | 93.73 | 93.61 | 86.72 | 74.27 | 0.7923 | 0.9362 | 89.83 | 95.61 |
| struct-256 | hybrid:ctx-bm25-lemma+ctx-e5 | **84.67** | 93.88 | 93.78 | 88.11 | 80.77 | 0.8211 | 0.926 | 94.08 | 96.86 |

### RQ4 late chunking

| Chunking | Retriever | **hit@512** | answer@512 | answer, single occ. | hit FACT | hit INTERP | nDCG@10 | MRR | hit@1024 | answer@1024 |
|---|---|---|---|---|---|---|---|---|---|---|
| struct-256 | bge-m3 | **82.63** | 93.25 | 93.27 | 87.82 | 76.76 | 0.8103 | 0.9438 | 91.04 | 95.22 |
| struct-256 | e5 | **83.87** | 92.94 | 92.92 | 87.98 | 79.2 | 0.8183 | 0.9423 | 92.0 | 95.14 |
| struct-256 | late-bge-m3 | **37.49** | 36.08 | 36.57 | 37.27 | 37.73 | 0.3638 | 0.55 | 44.48 | 40.47 |
| struct-256 | late-e5 | **86.71** | 80.86 | 80.82 | 81.62 | 92.49 | 0.8088 | 0.8553 | 93.14 | 87.29 |
| struct-256 | naive-mean-bge-m3 | **77.62** | 90.51 | 90.54 | 83.6 | 70.83 | 0.7535 | 0.9034 | 87.14 | 93.57 |
| struct-256 | naive-mean-e5 | **83.91** | 92.94 | 92.92 | 88.07 | 79.2 | 0.8198 | 0.9428 | 92.05 | 95.14 |

### RQ4 pipelines

| Chunking | Retriever | **hit@512** | answer@512 | answer, single occ. | hit FACT | hit INTERP | nDCG@10 | MRR | hit@1024 | answer@1024 |
|---|---|---|---|---|---|---|---|---|---|---|
| struct-256 | hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3 | **87.54** | 97.65 | 97.7 | 90.94 | 83.69 | 0.8489 | 0.9749 | 93.95 | 98.27 |
| struct-256 | hybrid:bm25-lemma+late-e5+rerank:BAAI/bge-reranker-v2-m3 | **87.99** | 97.18 | 97.19 | 90.89 | 84.7 | 0.8566 | 0.9729 | 94.67 | 97.57 |
| struct-256 | hybrid:ctx-bm25-lemma+ctx-e5+rerank-ctx:BAAI/bge-reranker-v2-m3 | **88.84** | 96.94 | 96.85 | 91.27 | 86.08 | 0.8776 | 0.9647 | 96.21 | 97.73 |
| struct-256 | hybrid:ctx-bm25-lemma+ctx-e5+rerank:BAAI/bge-reranker-v2-m3 | **87.97** | 97.49 | 97.44 | 91.06 | 84.46 | 0.8552 | 0.9751 | 94.49 | 97.96 |
| struct-256 | hybrid:ctx-bm25-lemma+late-e5+rerank:BAAI/bge-reranker-v2-m3 | **88.03** | 97.49 | 97.53 | 90.94 | 84.74 | 0.8579 | 0.9749 | 94.71 | 97.88 |


## Lexical overlap halves, primary candidates and references (design §4)

Median word-Jaccard overlap 0.054.

| Run | low-overlap hit@512 | high-overlap hit@512 |
|---|---|---|
| struct-256 / bm25-raw | 54.35 (2232) | 79.52 (2231) |
| ragturk / bm25-raw | 64.02 (2232) | 87.58 (2231) |
| struct-256 / bge-m3 | 77.96 (2232) | 87.32 (2231) |
| ragturk / bge-m3 | 83.11 (2232) | 90.59 (2231) |
| bm25-lemma | 60.53 (2232) | 82.07 (2231) |
| bm25-raw | 54.35 (2232) | 79.52 (2231) |
| intfloat/multilingual-e5-large | 78.54 (2232) | 89.20 (2231) |
| bge-m3 | 77.96 (2232) | 87.32 (2231) |
| intfloat/multilingual-e5-large+rerank:BAAI/bge-reranker-v2-m3 | 83.42 (2232) | 91.35 (2231) |
| intfloat/multilingual-e5-large | 78.54 (2232) | 89.20 (2231) |
| hybrid:ctx-bm25-lemma+ctx-e5+rerank:BAAI/bge-reranker-v2-m3 | 84.27 (2232) | 91.66 (2231) |
| hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3 | 83.78 (2232) | 91.30 (2231) |
| ctx-bm25-lemma | 71.37 (2232) | 87.67 (2231) |
| bm25-lemma | 60.53 (2232) | 82.12 (2231) |

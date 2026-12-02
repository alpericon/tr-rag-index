# Indexing decisions for Turkish RAG: results on D1

<!-- Generated from docs/report.tmpl.md by scripts/build_report.py; edit the template, not report.md. -->

## Summary

| Question | Candidate | Reference | Metric | Δ (points) | 95% CI | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|
| RQ1 chunking (BM25) | struct-256 / bm25-raw | ragturk / bm25-raw | answer@512 | +0.94 | [-0.47, +2.43] | 0.9632 | not significant |
| RQ1 chunking (bge-m3) | struct-256 / bge-m3 | ragturk / bge-m3 | answer@512 | +0.71 | [-0.55, +1.96] | 0.6422 | not significant |
| RQ2 sparse | bm25-lemma | bm25-raw | hit@512 | +4.37 | [+3.36, +5.40] | <0.0001 | recommended |
| RQ3 dense | e5 | bge-m3 | hit@512 | +1.23 | [+0.40, +2.06] | 0.0050 | significant, below threshold |
| RQ5 reranker | e5 → bge-reranker-v2-m3 | e5 | hit@512 | +3.52 | [+2.64, +4.39] | <0.0001 | recommended |
| RQ4 C1 vs C0 | hybrid(ctx-bm25-lemma, ctx-e5) → bge-reranker-v2-m3 | hybrid(bm25-lemma, e5) → bge-reranker-v2-m3 | hit@512 | +0.43 | [+0.16, +0.72] | 0.0086 | significant, below threshold |
| RQ4 contextual BM25 | ctx-bm25-lemma | bm25-lemma | hit@512 | +8.20 | [+7.15, +9.21] | <0.0001 | recommended |

## Results by research question

### RQ1 chunking

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|
| fixed-128 / bm25-raw | ragturk / bm25-raw | 1275 | 64 | 115 | -4.00 | [-6.04, -1.88] | 0.0010 | harmful |
| fixed-256 / bm25-raw | ragturk / bm25-raw | 1275 | 60 | 54 | +0.47 | [-1.18, +2.12] | 1.0000 | not significant |
| fixed-512 / bm25-raw | ragturk / bm25-raw | 1275 | 52 | 61 | -0.71 | [-2.27, +0.94] | 1.0000 | not significant |
| fixed-1024 / bm25-raw | ragturk / bm25-raw | 1275 | 62 | 155 | -7.29 | [-9.49, -5.10] | <0.0001 | harmful |
| fixed-256-o64 / bm25-raw | ragturk / bm25-raw | 1275 | 63 | 39 | +1.88 | [+0.31, +3.45] | 0.1115 | not significant |
| struct-256 / bm25-raw | ragturk / bm25-raw | 1275 | 50 | 38 | +0.94 | [-0.47, +2.43] | 0.9632 | not significant |
| struct-512 / bm25-raw | ragturk / bm25-raw | 1275 | 26 | 34 | -0.63 | [-1.80, +0.55] | 1.0000 | not significant |

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|
| fixed-128 / bge-m3 | ragturk / bge-m3 | 1275 | 51 | 115 | -5.02 | [-6.98, -3.06] | <0.0001 | harmful |
| fixed-256 / bge-m3 | ragturk / bge-m3 | 1275 | 32 | 115 | -6.51 | [-8.31, -4.71] | <0.0001 | harmful |
| fixed-512 / bge-m3 | ragturk / bge-m3 | 1275 | 16 | 209 | -15.14 | [-17.25, -13.02] | <0.0001 | harmful |
| fixed-1024 / bge-m3 | ragturk / bge-m3 | 1275 | 18 | 271 | -19.84 | [-22.20, -17.49] | <0.0001 | harmful |
| fixed-256-o64 / bge-m3 | ragturk / bge-m3 | 1275 | 39 | 93 | -4.24 | [-5.96, -2.51] | <0.0001 | harmful |
| struct-256 / bge-m3 | ragturk / bge-m3 | 1275 | 37 | 28 | +0.71 | [-0.55, +1.96] | 0.6422 | not significant |
| struct-512 / bge-m3 | ragturk / bge-m3 | 1275 | 13 | 19 | -0.47 | [-1.33, +0.39] | 0.6422 | not significant |

| Chunking | Run | hit@512 | answer@512 | hit FACTUAL | hit INTERPRETATION | hit@1024 |
|---|---|---|---|---|---|---|
| fixed-1024 | bge-m3 | 85.28 | 72.71 | 74.33 | 97.70 | 90.50 |
| fixed-1024 | bm25-raw | 85.82 | 80.94 | 78.84 | 93.74 | 93.10 |
| fixed-1024 | random-corpus | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| fixed-1024 | random-doc | 71.10 | 70.51 | 67.75 | 74.89 | 83.69 |
| fixed-128 | bge-m3 | 64.19 | 87.53 | 60.62 | 68.24 | 78.96 |
| fixed-128 | bm25-raw | 40.78 | 84.24 | 42.28 | 39.07 | 54.40 |
| fixed-128 | random-corpus | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| fixed-128 | random-doc | 52.90 | 52.16 | 52.66 | 53.18 | 81.07 |
| fixed-256-o64 | bge-m3 | 82.86 | 88.31 | 84.32 | 81.21 | 92.29 |
| fixed-256-o64 | bm25-raw | 73.56 | 90.12 | 80.61 | 65.57 | 84.27 |
| fixed-256-o64 | random-corpus | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| fixed-256-o64 | random-doc | 51.65 | 48.24 | 53.25 | 49.83 | 78.76 |
| fixed-256 | bge-m3 | 80.06 | 86.04 | 78.71 | 81.59 | 89.81 |
| fixed-256 | bm25-raw | 69.28 | 88.71 | 74.33 | 63.56 | 80.64 |
| fixed-256 | random-corpus | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| fixed-256 | random-doc | 53.98 | 54.59 | 54.43 | 53.47 | 80.42 |
| fixed-512 | bge-m3 | 84.38 | 77.41 | 78.41 | 91.15 | 91.80 |
| fixed-512 | bm25-raw | 83.37 | 87.53 | 82.42 | 84.46 | 92.25 |
| fixed-512 | random-corpus | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| fixed-512 | random-doc | 57.20 | 56.47 | 56.62 | 57.87 | 80.24 |
| ragturk | bge-m3 | 86.85 | 92.55 | 91.78 | 81.25 | 94.33 |
| ragturk | bm25-raw | 75.80 | 88.24 | 85.41 | 64.90 | 85.53 |
| ragturk | random-corpus | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 |
| ragturk | random-doc | 54.40 | 55.29 | 54.09 | 54.76 | 79.05 |
| struct-256 | bge-m3 | 82.63 | 93.25 | 87.82 | 76.76 | 91.04 |
| struct-256 | bm25-raw | 66.93 | 89.18 | 79.72 | 52.42 | 77.44 |
| struct-256 | random-corpus | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| struct-256 | random-doc | 53.89 | 56.00 | 54.68 | 52.99 | 80.82 |
| struct-512 | bge-m3 | 87.52 | 92.08 | 91.32 | 83.21 | 94.02 |
| struct-512 | bm25-raw | 75.94 | 87.61 | 83.98 | 66.81 | 84.92 |
| struct-512 | random-corpus | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| struct-512 | random-doc | 57.88 | 62.51 | 59.61 | 55.91 | 81.34 |

### RQ2 sparse retrieval

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|
| bm25-stem | bm25-raw | 4463 | 273 | 147 | +2.82 | [+1.90, +3.72] | <0.0001 | recommended |
| bm25-lemma | bm25-raw | 4463 | 366 | 171 | +4.37 | [+3.36, +5.40] | <0.0001 | recommended |
| hybrid(bm25-raw, bge-m3) | bm25-raw | 4463 | 567 | 42 | +11.76 | [+10.73, +12.82] | <0.0001 | recommended |
| hybrid(bm25-stem, bge-m3) | bm25-raw | 4463 | 648 | 73 | +12.88 | [+11.76, +14.00] | <0.0001 | recommended |
| hybrid(bm25-lemma, bge-m3) | bm25-raw | 4463 | 684 | 73 | +13.69 | [+12.53, +14.86] | <0.0001 | recommended |

| Run | hit@512 | answer@512 | hit FACTUAL | hit INTERPRETATION | hit@1024 |
|---|---|---|---|---|---|
| bm25-lemma | 71.30 | 89.33 | 81.16 | 60.11 | 80.53 |
| bm25-raw | 66.93 | 89.18 | 79.72 | 52.42 | 77.44 |
| bm25-stem | 69.75 | 89.25 | 80.78 | 57.25 | 80.01 |
| hybrid(bm25-lemma, bge-m3) | 80.62 | 93.57 | 87.35 | 72.98 | 89.16 |
| hybrid(bm25-raw, bge-m3) | 78.69 | 93.65 | 86.51 | 69.82 | 88.44 |
| hybrid(bm25-stem, bge-m3) | 79.81 | 93.18 | 86.93 | 71.74 | 88.95 |
| random-corpus | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| random-doc | 53.89 | 56.00 | 54.68 | 52.99 | 80.82 |

### RQ3 dense retrieval

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|
| e5 | bge-m3 | 4463 | 213 | 158 | +1.23 | [+0.40, +2.06] | 0.0050 | significant, below threshold |
| Qwen3-Embedding-0.6B | bge-m3 | 4463 | 159 | 407 | -5.56 | [-6.61, -4.55] | <0.0001 | harmful |
| Mursit-Large-TR-Retrieval | bge-m3 | 4463 | 145 | 554 | -9.16 | [-10.28, -8.04] | <0.0001 | harmful |
| trmteb-turkish-embedding | bge-m3 | 4463 | 129 | 985 | -19.18 | [-20.55, -17.86] | <0.0001 | harmful |

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|
| hybrid(bm25-lemma, e5) | e5 | 4463 | 177 | 310 | -2.98 | [-3.94, -2.04] | <0.0001 | harmful |

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|
| hybrid(bm25-lemma, e5) | e5 | 1275 | 30 | 20 | +0.78 | [-0.31, +1.88] | 0.2026 | not significant |

| Run | hit@512 | answer@512 | hit FACTUAL | hit INTERPRETATION | hit@1024 |
|---|---|---|---|---|---|
| Qwen3-Embedding-0.6B | 77.08 | 86.90 | 82.17 | 71.31 | 86.51 |
| bge-m3 | 82.63 | 93.25 | 87.82 | 76.76 | 91.04 |
| bm25-lemma | 71.30 | 89.33 | 81.16 | 60.11 | 80.53 |
| hybrid(bm25-lemma, e5) | 80.89 | 93.73 | 86.72 | 74.27 | 89.83 |
| e5 | 83.87 | 92.94 | 87.98 | 79.20 | 92.00 |
| Mursit-Large-TR-Retrieval | 73.47 | 83.53 | 77.61 | 68.77 | 84.54 |
| trmteb-turkish-embedding | 63.46 | 69.80 | 66.10 | 60.45 | 77.95 |

### RQ5 rerankers

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|
| e5 → ms-marco-MiniLM-L12-v2 | e5 | 4463 | 144 | 816 | -15.06 | [-16.36, -13.78] | <0.0001 | harmful |
| e5 → bge-reranker-v2-m3 | e5 | 4463 | 281 | 124 | +3.52 | [+2.64, +4.39] | <0.0001 | recommended |
| e5 → Qwen3-Reranker-0.6B | e5 | 4463 | 256 | 188 | +1.52 | [+0.60, +2.44] | 0.0014 | significant, below threshold |
| e5 → seroe/bge-reranker-v2-m3-turkish-triplet | e5 | 4463 | 271 | 125 | +3.27 | [+2.42, +4.15] | <0.0001 | recommended |
| e5 → seroe/Qwen3-Reranker-0.6B-turkish-triplet | e5 | 4463 | 55 | 2064 | -45.01 | [-46.56, -43.49] | <0.0001 | harmful |
| hybrid(bm25-lemma, e5) → bge-reranker-v2-m3 | e5 | 4463 | 292 | 128 | +3.67 | [+2.80, +4.57] | <0.0001 | recommended |

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|
| e5 → ms-marco-MiniLM-L12-v2 | e5 | 1275 | 27 | 78 | -4.00 | [-5.57, -2.43] | <0.0001 | harmful |
| e5 → bge-reranker-v2-m3 | e5 | 1275 | 55 | 2 | +4.16 | [+3.06, +5.33] | <0.0001 | recommended |
| e5 → Qwen3-Reranker-0.6B | e5 | 1275 | 50 | 7 | +3.37 | [+2.27, +4.55] | <0.0001 | recommended |
| e5 → seroe/bge-reranker-v2-m3-turkish-triplet | e5 | 1275 | 55 | 3 | +4.08 | [+2.98, +5.25] | <0.0001 | recommended |
| e5 → seroe/Qwen3-Reranker-0.6B-turkish-triplet | e5 | 1275 | 18 | 406 | -30.43 | [-33.18, -27.76] | <0.0001 | harmful |
| hybrid(bm25-lemma, e5) → bge-reranker-v2-m3 | e5 | 1275 | 62 | 2 | +4.71 | [+3.53, +5.96] | <0.0001 | recommended |

| Run | hit@512 | answer@512 | hit FACTUAL | hit INTERPRETATION | hit@1024 |
|---|---|---|---|---|---|
| hybrid(bm25-lemma, e5) → bge-reranker-v2-m3 | 87.54 | 97.65 | 90.94 | 83.69 | 93.97 |
| e5 | 83.87 | 92.94 | 87.98 | 79.20 | 92.00 |
| e5 → bge-reranker-v2-m3 | 87.39 | 97.10 | 90.56 | 83.79 | 93.70 |
| e5 → Qwen3-Reranker-0.6B | 85.39 | 96.31 | 89.67 | 80.54 | 92.31 |
| e5 → ms-marco-MiniLM-L12-v2 | 68.81 | 88.94 | 80.48 | 55.57 | 81.47 |
| e5 → seroe/Qwen3-Reranker-0.6B-turkish-triplet | 38.85 | 62.51 | 53.75 | 21.95 | 58.03 |
| e5 → seroe/bge-reranker-v2-m3-turkish-triplet | 87.14 | 97.02 | 90.30 | 83.55 | 93.55 |

### RQ4 contextual retrieval and late chunking

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|
| ctx-bm25-lemma | bm25-lemma | 4463 | 478 | 112 | +8.20 | [+7.15, +9.21] | <0.0001 | recommended |
| ctx-e5 | e5 | 4463 | 267 | 272 | -0.11 | [-1.14, +0.92] | 0.8632 | not significant |
| hybrid(ctx-bm25-lemma, ctx-e5) | hybrid(bm25-lemma, e5) | 4463 | 348 | 179 | +3.79 | [+2.78, +4.79] | <0.0001 | recommended |
| late-e5 | e5 | 4463 | 454 | 327 | +2.85 | [+1.64, +4.10] | <0.0001 | recommended |
| late-e5 | naive-mean-e5 | 4463 | 452 | 327 | +2.80 | [+1.59, +4.06] | <0.0001 | recommended |
| late-bge-m3 | naive-mean-bge-m3 | 4463 | 163 | 1954 | -40.13 | [-41.74, -38.52] | <0.0001 | harmful |
| late-bge-m3 | bge-m3 | 4463 | 117 | 2132 | -45.15 | [-46.74, -43.56] | <0.0001 | harmful |
| naive-mean-bge-m3 | bge-m3 | 4463 | 96 | 320 | -5.02 | [-5.92, -4.15] | <0.0001 | harmful |

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|
| ctx-bm25-lemma | bm25-lemma | 1275 | 54 | 16 | +2.98 | [+1.73, +4.31] | <0.0001 | recommended |
| ctx-e5 | e5 | 1275 | 35 | 59 | -1.88 | [-3.37, -0.39] | 0.0344 | significant, below threshold |
| hybrid(ctx-bm25-lemma, ctx-e5) | hybrid(bm25-lemma, e5) | 1275 | 30 | 28 | +0.16 | [-1.02, +1.33] | 0.8957 | not significant |
| late-e5 | e5 | 1275 | 29 | 183 | -12.08 | [-14.20, -9.96] | <0.0001 | harmful |
| late-e5 | naive-mean-e5 | 1275 | 29 | 183 | -12.08 | [-14.20, -9.96] | <0.0001 | harmful |
| late-bge-m3 | naive-mean-bge-m3 | 1275 | 5 | 699 | -54.43 | [-57.25, -51.61] | <0.0001 | harmful |
| late-bge-m3 | bge-m3 | 1275 | 6 | 735 | -57.18 | [-60.00, -54.35] | <0.0001 | harmful |
| naive-mean-bge-m3 | bge-m3 | 1275 | 10 | 45 | -2.75 | [-3.92, -1.65] | <0.0001 | harmful |

| Run | hit@512 | answer@512 | hit FACTUAL | hit INTERPRETATION | hit@1024 |
|---|---|---|---|---|---|
| bm25-lemma | 71.32 | 89.33 | 81.16 | 60.16 | 80.53 |
| ctx-bm25-lemma | 79.52 | 92.31 | 85.12 | 73.17 | 89.98 |
| ctx-e5 | 83.76 | 91.06 | 86.42 | 80.73 | 93.41 |
| e5 | 83.87 | 92.94 | 87.98 | 79.20 | 92.00 |
| hybrid(bm25-lemma, e5) | 80.89 | 93.73 | 86.72 | 74.27 | 89.83 |
| hybrid(ctx-bm25-lemma, ctx-e5) | 84.67 | 93.88 | 88.11 | 80.77 | 94.08 |

| Run | hit@512 | answer@512 | hit FACTUAL | hit INTERPRETATION | hit@1024 |
|---|---|---|---|---|---|
| bge-m3 | 82.63 | 93.25 | 87.82 | 76.76 | 91.04 |
| e5 | 83.87 | 92.94 | 87.98 | 79.20 | 92.00 |
| late-bge-m3 | 37.49 | 36.08 | 37.27 | 37.73 | 44.48 |
| late-e5 | 86.71 | 80.86 | 81.62 | 92.49 | 93.14 |
| naive-mean-bge-m3 | 77.62 | 90.51 | 83.60 | 70.83 | 87.14 |
| naive-mean-e5 | 83.91 | 92.94 | 88.07 | 79.20 | 92.05 |

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|
| hybrid(ctx-bm25-lemma, ctx-e5) → bge-reranker-v2-m3 | hybrid(bm25-lemma, e5) → bge-reranker-v2-m3 | 4463 | 30 | 11 | +0.43 | [+0.16, +0.72] | 0.0086 | significant, below threshold |
| hybrid(bm25-lemma, late-e5) → bge-reranker-v2-m3 | hybrid(bm25-lemma, e5) → bge-reranker-v2-m3 | 4463 | 30 | 10 | +0.45 | [+0.18, +0.74] | 0.0067 | significant, below threshold |
| hybrid(ctx-bm25-lemma, late-e5) → bge-reranker-v2-m3 | hybrid(bm25-lemma, e5) → bge-reranker-v2-m3 | 4463 | 31 | 9 | +0.49 | [+0.22, +0.78] | 0.0027 | significant, below threshold |
| hybrid(ctx-bm25-lemma, ctx-e5) → bge-reranker-v2-m3 (reads the context) | hybrid(bm25-lemma, e5) → bge-reranker-v2-m3 | 4463 | 242 | 184 | +1.30 | [+0.40, +2.22] | 0.0086 | significant, below threshold |

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|
| hybrid(ctx-bm25-lemma, ctx-e5) → bge-reranker-v2-m3 | hybrid(bm25-lemma, e5) → bge-reranker-v2-m3 | 1275 | 2 | 4 | -0.16 | [-0.55, +0.24] | 1.0000 | not significant |
| hybrid(bm25-lemma, late-e5) → bge-reranker-v2-m3 | hybrid(bm25-lemma, e5) → bge-reranker-v2-m3 | 1275 | 1 | 7 | -0.47 | [-0.94, -0.08] | 0.2812 | not significant |
| hybrid(ctx-bm25-lemma, late-e5) → bge-reranker-v2-m3 | hybrid(bm25-lemma, e5) → bge-reranker-v2-m3 | 1275 | 2 | 4 | -0.16 | [-0.55, +0.24] | 1.0000 | not significant |
| hybrid(ctx-bm25-lemma, ctx-e5) → bge-reranker-v2-m3 (reads the context) | hybrid(bm25-lemma, e5) → bge-reranker-v2-m3 | 1275 | 8 | 17 | -0.71 | [-1.49, +0.08] | 0.3233 | not significant |

| Run | hit@512 | answer@512 | hit FACTUAL | hit INTERPRETATION | hit@1024 |
|---|---|---|---|---|---|
| hybrid(bm25-lemma, e5) → bge-reranker-v2-m3 | 87.54 | 97.65 | 90.94 | 83.69 | 93.95 |
| hybrid(bm25-lemma, late-e5) → bge-reranker-v2-m3 | 87.99 | 97.18 | 90.89 | 84.70 | 94.67 |
| hybrid(ctx-bm25-lemma, ctx-e5) → bge-reranker-v2-m3 (reads the context) | 88.84 | 96.94 | 91.27 | 86.08 | 96.21 |
| hybrid(ctx-bm25-lemma, ctx-e5) → bge-reranker-v2-m3 | 87.97 | 97.49 | 91.06 | 84.46 | 94.49 |
| hybrid(ctx-bm25-lemma, late-e5) → bge-reranker-v2-m3 | 88.03 | 97.49 | 90.94 | 84.74 | 94.71 |

## End to end (Phase 2)

| Pipeline | Definition | judge accuracy | FACTUAL | INTERPRETATION | contains answer (eligible) | answered "not found" |
|---|---|---|---|---|---|---|
| B0 | fixed-512 / e5 | 50.6 | 66.0 | 35.2 | 38.4 (125) | 23.0 |
| P1 | struct-256 / e5 → bge-reranker-v2-m3 | 55.0 | 74.4 | 35.6 | 49.6 (125) | 17.0 |
| P2 | struct-256 / hybrid(bm25-lemma, e5) → bge-reranker-v2-m3 | 56.2 | 75.2 | 37.2 | 48.8 (125) | 17.2 |
| P3 | struct-256 / hybrid(ctx-bm25-lemma, ctx-e5) → bge-reranker-v2-m3 | 57.2 | 76.4 | 38.0 | 48.8 (125) | 16.8 |

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|
| P1 | B0 | 500 | 77 | 55 | +4.40 | [-0.20, +9.00] | 0.0672 | not significant |
| P2 | B0 | 500 | 80 | 52 | +5.60 | [+1.00, +10.00] | 0.0369 | recommended |
| P3 | B0 | 500 | 80 | 47 | +6.60 | [+2.20, +11.00] | 0.0130 | recommended |

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|
| P3 | P2 | 500 | 10 | 5 | +1.00 | [-0.40, +2.60] | 0.3018 | not significant |

| Pipeline | n | human: correct % | judge: correct % |
|---|---|---|---|
| B0 | 25 | 56.0 | 48.0 |
| P1 | 25 | 80.0 | 68.0 |
| P2 | 25 | 60.0 | 60.0 |
| P3 | 25 | 56.0 | 56.0 |

## Threats to validity

| Run | RQ | hit@512, low-overlap half | hit@512, high-overlap half |
|---|---|---|---|
| struct-256 / bm25-raw | rq1 | 54.35 | 79.52 |
| ragturk / bm25-raw | rq1 | 64.02 | 87.58 |
| struct-256 / bge-m3 | rq1 | 77.96 | 87.32 |
| ragturk / bge-m3 | rq1 | 83.11 | 90.59 |
| bm25-lemma | rq2 | 60.53 | 82.07 |
| bm25-raw | rq2 | 54.35 | 79.52 |
| e5 | rq3 | 78.54 | 89.20 |
| bge-m3 | rq3 | 77.96 | 87.32 |
| e5 → bge-reranker-v2-m3 | rq5 | 83.42 | 91.35 |
| e5 | rq5 | 78.54 | 89.20 |
| hybrid(ctx-bm25-lemma, ctx-e5) → bge-reranker-v2-m3 | rq4-pipeline | 84.27 | 91.66 |
| hybrid(bm25-lemma, e5) → bge-reranker-v2-m3 | rq4-pipeline | 83.78 | 91.30 |
| ctx-bm25-lemma | rq4-ctx | 71.37 | 87.67 |
| bm25-lemma | rq4-ctx | 60.53 | 82.12 |

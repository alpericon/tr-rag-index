# M4 RQ4 (dev): contextual retrieval and late chunking on `struct-256`

Dev: 1116 questions; answer_in_context eligible: 332. Primary budget 512 Qwen3 tokens.
Primary metric: hit@512; answer@512 also reported. Dev numbers select a configuration; claims are made on test in M5.
Paired tests are exact McNemar with Holm correction, reported as description only (PLAN-M4).

Corpus: **sub** (cost gate: {'full': 9.55, 'sub': 3.31} h estimated at 0.97 chunks/s). Contexts count only in the index, never in the budget.
Contexts: 11,567; cut at the token limit 3576; empty 0; non-Turkish script 523; mean 293.5 chars. Samples: `results/m4/context_samples.md`.

## Components without reranking

| Chunking | Retriever | **hit@512** | answer@512 | answer, single occ. | hit FACT | hit INTERP | nDCG@10 | MRR | hit@1024 | answer@1024 |
|---|---|---|---|---|---|---|---|---|---|---|
| struct-256 | bm25-lemma | **74.64** | 91.87 | 91.97 | 83.72 | 64.23 | 0.7333 | 0.9035 | 85.39 | 95.18 |
| struct-256 | ctx-bm25-lemma | **81.99** | 94.58 | 94.98 | 87.42 | 75.77 | 0.793 | 0.9142 | 91.76 | 95.78 |
| struct-256 | e5 | **87.19** | 94.58 | 94.65 | 91.78 | 81.92 | 0.8328 | 0.9419 | 94.09 | 97.89 |
| struct-256 | ctx-e5 | **86.65** | 93.07 | 93.31 | 89.6 | 83.27 | 0.8381 | 0.9187 | 95.34 | 96.39 |
| struct-256 | hybrid:bm25-lemma+e5 | **83.96** | 95.78 | 95.32 | 90.27 | 76.73 | 0.8078 | 0.9375 | 92.92 | 96.69 |
| struct-256 | hybrid:ctx-bm25-lemma+ctx-e5 | **87.01** | 95.18 | 95.32 | 91.11 | 82.31 | 0.8366 | 0.935 | 95.79 | 97.29 |
| struct-256 | e5 | **87.19** | 94.58 | 94.65 | 91.78 | 81.92 | 0.8328 | 0.9419 | 94.09 | 97.89 |
| struct-256 | naive-mean-e5 | **87.1** | 94.58 | 94.65 | 91.78 | 81.73 | 0.8351 | 0.9441 | 94.18 | 97.89 |
| struct-256 | late-e5 | **89.78** | 86.75 | 86.62 | 85.57 | 94.62 | 0.8233 | 0.8635 | 94.35 | 90.96 |
| struct-256 | bge-m3 | **85.57** | 96.39 | 96.32 | 90.94 | 79.42 | 0.824 | 0.943 | 93.82 | 97.89 |
| struct-256 | naive-mean-bge-m3 | **81.9** | 93.67 | 93.65 | 87.75 | 75.19 | 0.7798 | 0.9126 | 91.31 | 96.69 |
| struct-256 | late-bge-m3 | **42.92** | 42.47 | 41.47 | 42.95 | 42.88 | 0.4036 | 0.5895 | 50.99 | 49.4 |

| Config | index seconds | truncated / oversize |
|---|---|---|
| bm25-lemma | 79.1 | None |
| ctx-bm25-lemma | 84.9 | None |
| ctx-e5 | 64.3 | 0 |
| e5 | 40.1 | 0 |
| hybrid:bm25-lemma+e5 | None | None |
| hybrid:ctx-bm25-lemma+ctx-e5 | None | None |
| bge-m3 | 42.3 | 0 |
| e5 | 0.7 | 0 |
| late-bge-m3 | 65.7 | 0 |
| late-e5 | 57.1 | 0 |
| naive-mean-bge-m3 | 143.4 | 0 |
| naive-mean-e5 | 136.5 | 0 |

### Paired hit@512, components

| Candidate | Reference | n | wins | losses | p | p (Holm) |
|---|---|---|---|---|---|---|
| struct-256 / ctx-bm25-lemma | struct-256 / bm25-lemma | 1116 | 107 | 25 | 0.0000 | 0.0000 |
| struct-256 / ctx-e5 | struct-256 / e5 | 1116 | 58 | 64 | 0.6510 | 0.6510 |
| struct-256 / hybrid:ctx-bm25-lemma+ctx-e5 | struct-256 / hybrid:bm25-lemma+e5 | 1116 | 78 | 44 | 0.0027 | 0.0053 |
| struct-256 / late-e5 | struct-256 / e5 | 1116 | 93 | 64 | 0.0251 | 0.0415 |
| struct-256 / late-e5 | struct-256 / naive-mean-e5 | 1116 | 94 | 64 | 0.0208 | 0.0415 |
| struct-256 / late-bge-m3 | struct-256 / naive-mean-bge-m3 | 1116 | 32 | 467 | 0.0000 | 0.0000 |
| struct-256 / late-bge-m3 | struct-256 / bge-m3 | 1116 | 27 | 503 | 0.0000 | 0.0000 |
| struct-256 / naive-mean-bge-m3 | struct-256 / bge-m3 | 1116 | 22 | 63 | 0.0000 | 0.0000 |

### Paired answer@512, components

| Candidate | Reference | n | wins | losses | p | p (Holm) |
|---|---|---|---|---|---|---|
| struct-256 / ctx-bm25-lemma | struct-256 / bm25-lemma | 332 | 11 | 2 | 0.0225 | 0.0674 |
| struct-256 / ctx-e5 | struct-256 / e5 | 332 | 5 | 10 | 0.3018 | 0.6035 |
| struct-256 / hybrid:ctx-bm25-lemma+ctx-e5 | struct-256 / hybrid:bm25-lemma+e5 | 332 | 5 | 7 | 0.7744 | 0.7744 |
| struct-256 / late-e5 | struct-256 / e5 | 332 | 6 | 32 | 0.0000 | 0.0001 |
| struct-256 / late-e5 | struct-256 / naive-mean-e5 | 332 | 6 | 32 | 0.0000 | 0.0001 |
| struct-256 / late-bge-m3 | struct-256 / naive-mean-bge-m3 | 332 | 0 | 170 | 0.0000 | 0.0000 |
| struct-256 / late-bge-m3 | struct-256 / bge-m3 | 332 | 0 | 179 | 0.0000 | 0.0000 |
| struct-256 / naive-mean-bge-m3 | struct-256 / bge-m3 | 332 | 2 | 11 | 0.0225 | 0.0225 |

## Pipelines (best late dense by hit@512: `late-e5`)

| Chunking | Retriever | **hit@512** | answer@512 | answer, single occ. | hit FACT | hit INTERP | nDCG@10 | MRR | hit@1024 | answer@1024 |
|---|---|---|---|---|---|---|---|---|---|---|
| struct-256 | hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3 | **90.77** | 98.49 | 98.33 | 93.79 | 87.31 | 0.8608 | 0.9777 | 95.7 | 98.49 |
| struct-256 | hybrid:ctx-bm25-lemma+ctx-e5+rerank:BAAI/bge-reranker-v2-m3 | **90.95** | 98.8 | 99.0 | 94.13 | 87.31 | 0.8666 | 0.9795 | 96.33 | 99.7 |
| struct-256 | hybrid:bm25-lemma+late-e5+rerank:BAAI/bge-reranker-v2-m3 | **90.68** | 96.99 | 96.99 | 93.29 | 87.69 | 0.8655 | 0.9731 | 95.88 | 97.29 |
| struct-256 | hybrid:ctx-bm25-lemma+late-e5+rerank:BAAI/bge-reranker-v2-m3 | **90.59** | 97.59 | 97.66 | 93.46 | 87.31 | 0.8671 | 0.9751 | 95.79 | 98.19 |
| struct-256 | hybrid:ctx-bm25-lemma+ctx-e5+rerank-ctx:BAAI/bge-reranker-v2-m3 | **89.87** | 98.19 | 98.33 | 92.79 | 86.54 | 0.8855 | 0.9705 | 97.31 | 99.7 |

### Paired hit@512 vs C0 (`hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3`)

| Candidate | Reference | n | wins | losses | p | p (Holm) |
|---|---|---|---|---|---|---|
| struct-256 / hybrid:ctx-bm25-lemma+ctx-e5+rerank:BAAI/bge-reranker-v2-m3 | struct-256 / hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3 | 1116 | 5 | 3 | 0.7266 | 1.0000 |
| struct-256 / hybrid:bm25-lemma+late-e5+rerank:BAAI/bge-reranker-v2-m3 | struct-256 / hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3 | 1116 | 3 | 4 | 1.0000 | 1.0000 |
| struct-256 / hybrid:ctx-bm25-lemma+late-e5+rerank:BAAI/bge-reranker-v2-m3 | struct-256 / hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3 | 1116 | 2 | 4 | 0.6875 | 1.0000 |
| struct-256 / hybrid:ctx-bm25-lemma+ctx-e5+rerank-ctx:BAAI/bge-reranker-v2-m3 | struct-256 / hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3 | 1116 | 41 | 51 | 0.3481 | 1.0000 |

### Paired answer@512 vs C0 (`hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3`)

| Candidate | Reference | n | wins | losses | p | p (Holm) |
|---|---|---|---|---|---|---|
| struct-256 / hybrid:ctx-bm25-lemma+ctx-e5+rerank:BAAI/bge-reranker-v2-m3 | struct-256 / hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3 | 332 | 2 | 1 | 1.0000 | 1.0000 |
| struct-256 / hybrid:bm25-lemma+late-e5+rerank:BAAI/bge-reranker-v2-m3 | struct-256 / hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3 | 332 | 0 | 5 | 0.0625 | 0.2500 |
| struct-256 / hybrid:ctx-bm25-lemma+late-e5+rerank:BAAI/bge-reranker-v2-m3 | struct-256 / hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3 | 332 | 0 | 3 | 0.2500 | 0.7500 |
| struct-256 / hybrid:ctx-bm25-lemma+ctx-e5+rerank-ctx:BAAI/bge-reranker-v2-m3 | struct-256 / hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3 | 332 | 2 | 3 | 1.0000 | 1.0000 |

**M5 configuration (highest hit@512 among C0–C3; ties to the earlier one, C0 first): `hybrid:ctx-bm25-lemma+ctx-e5+rerank:BAAI/bge-reranker-v2-m3`**

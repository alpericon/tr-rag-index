# M3 RQ5 (dev): rerankers on `struct-256` (top-50 of the pool reordered)

Dev: 1116 questions; answer_in_context eligible: 332. Primary budget 512 Qwen3 tokens.
Primary metric: hit@512; answer@512 also reported. Dev numbers select a configuration; claims are made on test in M5.
Paired tests are exact McNemar with Holm correction, reported as description only (PLAN-M3).

| Chunking | Retriever | **hit@512** | answer@512 | answer, single occ. | hit FACT | hit INTERP | nDCG@10 | MRR | hit@1024 | answer@1024 |
|---|---|---|---|---|---|---|---|---|---|---|
| struct-256 | intfloat/multilingual-e5-large | **84.68** | 91.87 | 91.97 | 89.6 | 79.04 | 0.813 | 0.9322 | 92.38 | 95.78 |
| struct-256 | intfloat/multilingual-e5-large+rerank:cross-encoder/ms-marco-MiniLM-L12-v2 | **70.07** | 90.66 | 90.97 | 81.21 | 57.31 | 0.7206 | 0.9003 | 82.71 | 95.18 |
| struct-256 | intfloat/multilingual-e5-large+rerank:BAAI/bge-reranker-v2-m3 | **89.52** | 97.29 | 97.66 | 92.62 | 85.96 | 0.8468 | 0.9738 | 94.0 | 97.89 |
| struct-256 | intfloat/multilingual-e5-large+rerank:Qwen/Qwen3-Reranker-0.6B | **87.19** | 97.89 | 98.33 | 91.44 | 82.31 | 0.82 | 0.9618 | 93.28 | 98.19 |
| struct-256 | intfloat/multilingual-e5-large+rerank:seroe/bge-reranker-v2-m3-turkish-triplet | **89.16** | 97.29 | 97.66 | 92.28 | 85.58 | 0.8465 | 0.9712 | 93.91 | 97.89 |
| struct-256 | intfloat/multilingual-e5-large+rerank:seroe/Qwen3-Reranker-0.6B-turkish-triplet | **40.59** | 63.25 | 63.55 | 56.04 | 22.88 | 0.4521 | 0.5741 | 58.42 | 76.81 |
| struct-256 | hybrid:bm25-lemma+intfloat/multilingual-e5-large+rerank:BAAI/bge-reranker-v2-m3 | **89.78** | 97.89 | 97.99 | 92.95 | 86.15 | 0.8502 | 0.976 | 94.44 | 98.19 |

| Config | dtype | max length | pairs | truncated | pairs/s |
|---|---|---|---|---|---|
| intfloat/multilingual-e5-large+rerank:cross-encoder/ms-marco-MiniLM-L12-v2 | torch.float16 | 512 | 55,800 | 2 | 1226.4 |
| intfloat/multilingual-e5-large+rerank:BAAI/bge-reranker-v2-m3 | torch.float16 | 512 | 55,800 | 0 | 205.3 |
| intfloat/multilingual-e5-large+rerank:Qwen/Qwen3-Reranker-0.6B | torch.bfloat16 | 512 | 55,800 | 0 | 51.5 |
| intfloat/multilingual-e5-large+rerank:seroe/bge-reranker-v2-m3-turkish-triplet | torch.float16 | 512 | 55,800 | 0 | 194.6 |
| intfloat/multilingual-e5-large+rerank:seroe/Qwen3-Reranker-0.6B-turkish-triplet | torch.bfloat16 | 512 | 55,800 | 0 | 63.4 |
| hybrid:bm25-lemma+intfloat/multilingual-e5-large+rerank:BAAI/bge-reranker-v2-m3 | torch.float16 | 512 | 55,800 | 0 | 205.8 |

## Paired hit@512 vs intfloat/multilingual-e5-large without reranking

| Candidate | Reference | n | wins | losses | p | p (Holm) |
|---|---|---|---|---|---|---|
| struct-256 / intfloat/multilingual-e5-large+rerank:cross-encoder/ms-marco-MiniLM-L12-v2 | struct-256 / intfloat/multilingual-e5-large | 1116 | 35 | 198 | 0.0000 | 0.0000 |
| struct-256 / intfloat/multilingual-e5-large+rerank:BAAI/bge-reranker-v2-m3 | struct-256 / intfloat/multilingual-e5-large | 1116 | 81 | 27 | 0.0000 | 0.0000 |
| struct-256 / intfloat/multilingual-e5-large+rerank:Qwen/Qwen3-Reranker-0.6B | struct-256 / intfloat/multilingual-e5-large | 1116 | 78 | 50 | 0.0167 | 0.0167 |
| struct-256 / intfloat/multilingual-e5-large+rerank:seroe/bge-reranker-v2-m3-turkish-triplet | struct-256 / intfloat/multilingual-e5-large | 1116 | 77 | 27 | 0.0000 | 0.0000 |
| struct-256 / intfloat/multilingual-e5-large+rerank:seroe/Qwen3-Reranker-0.6B-turkish-triplet | struct-256 / intfloat/multilingual-e5-large | 1116 | 16 | 508 | 0.0000 | 0.0000 |
| struct-256 / hybrid:bm25-lemma+intfloat/multilingual-e5-large+rerank:BAAI/bge-reranker-v2-m3 | struct-256 / intfloat/multilingual-e5-large | 1116 | 84 | 27 | 0.0000 | 0.0000 |

## Paired answer@512 vs intfloat/multilingual-e5-large without reranking

| Candidate | Reference | n | wins | losses | p | p (Holm) |
|---|---|---|---|---|---|---|
| struct-256 / intfloat/multilingual-e5-large+rerank:cross-encoder/ms-marco-MiniLM-L12-v2 | struct-256 / intfloat/multilingual-e5-large | 332 | 9 | 13 | 0.5235 | 0.5235 |
| struct-256 / intfloat/multilingual-e5-large+rerank:BAAI/bge-reranker-v2-m3 | struct-256 / intfloat/multilingual-e5-large | 332 | 19 | 1 | 0.0000 | 0.0001 |
| struct-256 / intfloat/multilingual-e5-large+rerank:Qwen/Qwen3-Reranker-0.6B | struct-256 / intfloat/multilingual-e5-large | 332 | 21 | 1 | 0.0000 | 0.0001 |
| struct-256 / intfloat/multilingual-e5-large+rerank:seroe/bge-reranker-v2-m3-turkish-triplet | struct-256 / intfloat/multilingual-e5-large | 332 | 19 | 1 | 0.0000 | 0.0001 |
| struct-256 / intfloat/multilingual-e5-large+rerank:seroe/Qwen3-Reranker-0.6B-turkish-triplet | struct-256 / intfloat/multilingual-e5-large | 332 | 5 | 100 | 0.0000 | 0.0000 |
| struct-256 / hybrid:bm25-lemma+intfloat/multilingual-e5-large+rerank:BAAI/bge-reranker-v2-m3 | struct-256 / intfloat/multilingual-e5-large | 332 | 21 | 1 | 0.0000 | 0.0001 |

**M4 base (highest hit@512 among: no reranking, intfloat/multilingual-e5-large pool x rerankers, hybrid pool x best reranker; ties to the earlier one): `hybrid:bm25-lemma+intfloat/multilingual-e5-large+rerank:BAAI/bge-reranker-v2-m3`**

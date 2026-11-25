# M2 RQ3 (dev): embedding models on `struct-256`

Dev: 1116 questions; answer_in_context eligible: 332. Primary budget 512 Qwen3 tokens.
Primary metric: hit@512. Dev numbers select a configuration; claims are made on test in M5.
Paired tests are exact McNemar with Holm correction, reported as description only (PLAN-M2).

| Chunking | Retriever | **hit@512** | answer@512 | answer, single occ. | hit FACT | hit INTERP | nDCG@10 | MRR | hit@1024 | answer@1024 |
|---|---|---|---|---|---|---|---|---|---|---|
| struct-256 | bge-m3 | **83.6** | 93.37 | 93.65 | 88.26 | 78.27 | 0.8062 | 0.9339 | 91.76 | 95.78 |
| struct-256 | intfloat/multilingual-e5-large | **84.68** | 91.87 | 91.97 | 89.6 | 79.04 | 0.813 | 0.9322 | 92.38 | 95.78 |
| struct-256 | Qwen/Qwen3-Embedding-0.6B | **79.12** | 90.96 | 91.3 | 85.07 | 72.31 | 0.7628 | 0.9022 | 88.08 | 93.98 |
| struct-256 | newmindai/Mursit-Large-TR-Retrieval | **73.39** | 81.33 | 81.61 | 78.52 | 67.5 | 0.729 | 0.8687 | 83.69 | 87.35 |
| struct-256 | trmteb/turkish-embedding-model | **64.7** | 74.7 | 74.25 | 67.45 | 61.54 | 0.6592 | 0.7757 | 78.85 | 80.72 |
| struct-256 | bm25-lemma | **70.34** | 90.06 | 90.64 | 79.7 | 59.62 | 0.7085 | 0.8863 | 82.08 | 93.67 |
| struct-256 | hybrid:bm25-lemma+intfloat/multilingual-e5-large | **81.81** | 93.67 | 94.31 | 89.09 | 73.46 | 0.7897 | 0.9281 | 90.59 | 95.78 |

| Model | dtype | max tokens | truncated chunks | index seconds |
|---|---|---|---|---|
| bge-m3 | torch.float16 | 8192 | 0 | 2.3 |
| intfloat/multilingual-e5-large | torch.float16 | 512 | 0 | 174.0 |
| Qwen/Qwen3-Embedding-0.6B | torch.bfloat16 | 8192 | 0 | 447.5 |
| newmindai/Mursit-Large-TR-Retrieval | torch.bfloat16 | 2048 | 0 | 393.4 |
| trmteb/turkish-embedding-model | torch.float16 | 512 | 0 | 91.7 |

## Paired hit@512 vs bge-m3

| Candidate | Reference | n | wins | losses | p | p (Holm) |
|---|---|---|---|---|---|---|
| struct-256 / intfloat/multilingual-e5-large | struct-256 / bge-m3 | 1116 | 48 | 36 | 0.2299 | 0.2299 |
| struct-256 / Qwen/Qwen3-Embedding-0.6B | struct-256 / bge-m3 | 1116 | 41 | 91 | 0.0000 | 0.0000 |
| struct-256 / newmindai/Mursit-Large-TR-Retrieval | struct-256 / bge-m3 | 1116 | 25 | 139 | 0.0000 | 0.0000 |
| struct-256 / trmteb/turkish-embedding-model | struct-256 / bge-m3 | 1116 | 26 | 237 | 0.0000 | 0.0000 |

## Paired hit@512: final hybrid vs the selected embedder

| Candidate | Reference | n | wins | losses | p | p (Holm) |
|---|---|---|---|---|---|---|
| struct-256 / hybrid:bm25-lemma+intfloat/multilingual-e5-large | struct-256 / intfloat/multilingual-e5-large | 1116 | 47 | 79 | 0.0055 | 0.0055 |

## Paired answer@512: final hybrid vs the selected embedder

| Candidate | Reference | n | wins | losses | p | p (Holm) |
|---|---|---|---|---|---|---|
| struct-256 / hybrid:bm25-lemma+intfloat/multilingual-e5-large | struct-256 / intfloat/multilingual-e5-large | 332 | 11 | 5 | 0.2101 | 0.2101 |

**Selected embedder: `intfloat/multilingual-e5-large`. Final hybrid: `hybrid:bm25-lemma+intfloat/multilingual-e5-large`. M3 base (best of sparse / dense / hybrid by hit@512): `intfloat/multilingual-e5-large`**

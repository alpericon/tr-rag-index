# M2 RQ2 (dev): Turkish sparse retrieval on `struct-256`

Dev: 1116 questions; answer_in_context eligible: 332. Primary budget 512 Qwen3 tokens.
Primary metric: hit@512. Dev numbers select a configuration; claims are made on test in M5.
Paired tests are exact McNemar with Holm correction, reported as description only (PLAN-M2).

| Chunking | Retriever | **hit@512** | answer@512 | answer, single occ. | hit FACT | hit INTERP | nDCG@10 | MRR | hit@1024 | answer@1024 |
|---|---|---|---|---|---|---|---|---|---|---|
| struct-256 | bm25-raw | **67.03** | 90.06 | 89.97 | 78.86 | 53.46 | 0.6757 | 0.8552 | 79.39 | 94.28 |
| struct-256 | bm25-stem | **70.07** | 91.87 | 91.97 | 81.21 | 57.31 | 0.7004 | 0.8797 | 80.91 | 93.98 |
| struct-256 | bm25-lemma | **70.34** | 90.06 | 90.64 | 79.7 | 59.62 | 0.7085 | 0.8863 | 82.08 | 93.67 |
| struct-256 | hybrid:bm25-raw+bge-m3 | **79.84** | 94.28 | 93.98 | 88.09 | 70.38 | 0.7767 | 0.926 | 89.87 | 96.99 |
| struct-256 | hybrid:bm25-stem+bge-m3 | **81.63** | 94.58 | 94.31 | 89.43 | 72.69 | 0.783 | 0.9299 | 90.59 | 97.29 |
| struct-256 | hybrid:bm25-lemma+bge-m3 | **81.18** | 93.98 | 93.98 | 87.92 | 73.46 | 0.7844 | 0.9299 | 90.32 | 96.69 |
| struct-256 | random-doc | **54.39** | 59.04 | 57.19 | 54.7 | 54.04 | 0.5425 | 0.5348 | 82.89 | 83.43 |
| struct-256 | random-corpus | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0004 | 0.0008 | 0.0 | 0.0 |

## Paired hit@512 vs bm25-raw

| Candidate | Reference | n | wins | losses | p | p (Holm) |
|---|---|---|---|---|---|---|
| struct-256 / bm25-stem | struct-256 / bm25-raw | 1116 | 74 | 40 | 0.0019 | 0.0037 |
| struct-256 / bm25-lemma | struct-256 / bm25-raw | 1116 | 86 | 49 | 0.0018 | 0.0037 |
| struct-256 / hybrid:bm25-raw+bge-m3 | struct-256 / bm25-raw | 1116 | 154 | 11 | 0.0000 | 0.0000 |
| struct-256 / hybrid:bm25-stem+bge-m3 | struct-256 / bm25-raw | 1116 | 178 | 15 | 0.0000 | 0.0000 |
| struct-256 / hybrid:bm25-lemma+bge-m3 | struct-256 / bm25-raw | 1116 | 175 | 17 | 0.0000 | 0.0000 |

## Lexical overlap (question vs gold, word Jaccard; median split; design §4 validity threat)

| Retriever | low-overlap hit@512 (n) | high-overlap hit@512 (n) |
|---|---|---|
| bm25-raw | 54.2 (559) | 79.89 (557) |
| bm25-stem | 57.96 (559) | 82.23 (557) |
| bm25-lemma | 58.5 (559) | 82.23 (557) |
| hybrid:bm25-raw+bge-m3 | 72.09 (559) | 87.61 (557) |
| hybrid:bm25-stem+bge-m3 | 74.6 (559) | 88.69 (557) |
| hybrid:bm25-lemma+bge-m3 | 73.88 (559) | 88.51 (557) |

Median overlap: 0.055.

**Selected sparse retriever (highest hit@512; ties to the simpler one): `bm25-lemma`**

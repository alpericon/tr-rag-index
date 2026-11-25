# M2 RQ1 (dev): chunking

Dev: 1116 questions; answer_in_context eligible: 332. Primary budget 512 Qwen3 tokens.
Primary metric: answer@512 (design §4, rule (a)); hit@512 auxiliary, no veto. Dev numbers select a configuration; claims are made on test in M5.
Paired tests are exact McNemar with Holm correction, reported as description only (PLAN-M2).

Chunk counts and mean tokens per chunk are in the .summary.json files.

| Chunking | Retriever | **hit@512** | answer@512 | answer, single occ. | hit FACT | hit INTERP | nDCG@10 | MRR | hit@1024 | answer@1024 |
|---|---|---|---|---|---|---|---|---|---|---|
| ragturk | bm25-raw | **76.52** | 90.36 | 90.3 | 86.24 | 65.38 | 0.7579 | 0.8775 | 86.92 | 92.77 |
| ragturk | bge-m3 | **87.19** | 92.77 | 92.98 | 90.27 | 83.65 | 0.8536 | 0.9351 | 94.35 | 94.58 |
| ragturk | random-doc | **57.44** | 62.05 | 61.54 | 57.05 | 57.88 | 0.612 | 0.6162 | 82.89 | 83.73 |
| ragturk | random-corpus | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0003 | 0.0004 | 0.0 | 0.0 |
| fixed-128 | bm25-raw | **42.2** | 83.73 | 82.61 | 41.44 | 43.08 | 0.5841 | 0.8837 | 56.63 | 88.55 |
| fixed-128 | bge-m3 | **64.34** | 88.55 | 88.29 | 61.41 | 67.69 | 0.7192 | 0.9356 | 80.47 | 92.47 |
| fixed-128 | random-doc | **52.78** | 52.71 | 51.17 | 53.69 | 51.73 | 0.6363 | 0.6619 | 82.8 | 80.72 |
| fixed-128 | random-corpus | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0002 | 0.001 | 0.0 | 0.0 |
| fixed-256 | bm25-raw | **68.37** | 87.35 | 87.29 | 71.81 | 64.42 | 0.77 | 0.9081 | 81.09 | 91.27 |
| fixed-256 | bge-m3 | **80.11** | 86.75 | 87.29 | 79.03 | 81.35 | 0.8505 | 0.9404 | 90.32 | 92.47 |
| fixed-256 | random-doc | **56.54** | 56.63 | 54.85 | 57.55 | 55.38 | 0.7061 | 0.7124 | 82.53 | 83.43 |
| fixed-256 | random-corpus | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0005 | 0.0008 | 0.0 | 0.0 |
| fixed-512 | bm25-raw | **85.93** | 86.14 | 86.62 | 85.4 | 86.54 | 0.9079 | 0.9359 | 93.28 | 93.98 |
| fixed-512 | bge-m3 | **84.95** | 80.42 | 80.27 | 78.86 | 91.92 | 0.9083 | 0.9224 | 92.29 | 87.35 |
| fixed-512 | random-doc | **58.06** | 57.53 | 56.86 | 56.71 | 59.62 | 0.761 | 0.7467 | 81.27 | 84.64 |
| fixed-512 | random-corpus | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0003 | 0.0 | 0.0 |
| fixed-1024 | bm25-raw | **84.77** | 77.41 | 78.26 | 78.36 | 92.12 | 0.956 | 0.9478 | 93.46 | 91.87 |
| fixed-1024 | bge-m3 | **84.95** | 74.4 | 74.58 | 74.83 | 96.54 | 0.9321 | 0.927 | 90.68 | 84.34 |
| fixed-1024 | random-doc | **73.03** | 69.28 | 69.23 | 68.46 | 78.27 | 0.8827 | 0.8463 | 86.47 | 84.94 |
| fixed-1024 | random-corpus | **0.09** | 0.0 | 0.0 | 0.0 | 0.19 | 0.0019 | 0.002 | 0.18 | 0.0 |
| fixed-256-o64 | bm25-raw | **72.85** | 89.46 | 89.63 | 77.85 | 67.12 | 0.7436 | 0.9095 | 83.87 | 93.07 |
| fixed-256-o64 | bge-m3 | **82.97** | 90.36 | 90.64 | 84.23 | 81.54 | 0.8377 | 0.949 | 93.46 | 93.98 |
| fixed-256-o64 | random-doc | **53.23** | 54.52 | 51.84 | 54.36 | 51.92 | 0.6924 | 0.7287 | 80.02 | 79.52 |
| fixed-256-o64 | random-corpus | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0003 | 0.0 | 0.0 |
| struct-256 | bm25-raw | **67.03** | 90.06 | 89.97 | 78.86 | 53.46 | 0.6757 | 0.8552 | 79.39 | 94.28 |
| struct-256 | bge-m3 | **83.6** | 93.37 | 93.65 | 88.26 | 78.27 | 0.8062 | 0.9339 | 91.76 | 95.78 |
| struct-256 | random-doc | **54.57** | 57.83 | 56.86 | 54.19 | 55.0 | 0.5425 | 0.5363 | 82.8 | 81.33 |
| struct-256 | random-corpus | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0002 | 0.0 | 0.0 |
| struct-512 | bm25-raw | **77.24** | 88.55 | 88.96 | 85.07 | 68.27 | 0.7728 | 0.8553 | 86.29 | 91.57 |
| struct-512 | bge-m3 | **88.08** | 91.87 | 92.31 | 90.6 | 85.19 | 0.876 | 0.9327 | 93.73 | 95.18 |
| struct-512 | random-doc | **59.68** | 64.46 | 63.55 | 59.73 | 59.62 | 0.5585 | 0.507 | 83.15 | 87.05 |
| struct-512 | random-corpus | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0001 | 0.0 | 0.0 |

## Paired answer@512 vs ragturk, bm25-raw

| Candidate | Reference | n | wins | losses | p | p (Holm) |
|---|---|---|---|---|---|---|
| fixed-128 / bm25-raw | ragturk / bm25-raw | 332 | 9 | 31 | 0.0007 | 0.0041 |
| fixed-256 / bm25-raw | ragturk / bm25-raw | 332 | 7 | 17 | 0.0639 | 0.2557 |
| fixed-512 / bm25-raw | ragturk / bm25-raw | 332 | 11 | 25 | 0.0288 | 0.1441 |
| fixed-1024 / bm25-raw | ragturk / bm25-raw | 332 | 10 | 53 | 0.0000 | 0.0000 |
| fixed-256-o64 / bm25-raw | ragturk / bm25-raw | 332 | 9 | 12 | 0.6636 | 1.0000 |
| struct-256 / bm25-raw | ragturk / bm25-raw | 332 | 7 | 8 | 1.0000 | 1.0000 |
| struct-512 / bm25-raw | ragturk / bm25-raw | 332 | 5 | 11 | 0.2101 | 0.6303 |

## Paired answer@512 vs ragturk, bge-m3

| Candidate | Reference | n | wins | losses | p | p (Holm) |
|---|---|---|---|---|---|---|
| fixed-128 / bge-m3 | ragturk / bge-m3 | 332 | 10 | 24 | 0.0243 | 0.0972 |
| fixed-256 / bge-m3 | ragturk / bge-m3 | 332 | 5 | 25 | 0.0003 | 0.0016 |
| fixed-512 / bge-m3 | ragturk / bge-m3 | 332 | 3 | 44 | 0.0000 | 0.0000 |
| fixed-1024 / bge-m3 | ragturk / bge-m3 | 332 | 3 | 64 | 0.0000 | 0.0000 |
| fixed-256-o64 / bge-m3 | ragturk / bge-m3 | 332 | 9 | 17 | 0.1686 | 0.5059 |
| struct-256 / bge-m3 | ragturk / bge-m3 | 332 | 5 | 3 | 0.7266 | 0.9062 |
| struct-512 / bge-m3 | ragturk / bge-m3 | 332 | 2 | 5 | 0.4531 | 0.9062 |

**Selected chunking (mean answer@512 over bm25-raw, bge-m3; ties by hit): `struct-256`**

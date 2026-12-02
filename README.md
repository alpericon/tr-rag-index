# tr-rag-index

How much do indexing decisions (chunking, Turkish-aware sparse retrieval, embedding model, contextual
retrieval / late chunking, reranker) matter for RAG on long, native Turkish documents? Every comparison is
paired and tested for significance.

- Design: [docs/design.md](docs/design.md) (in Turkish)
- Current plan: [PLAN-M0.md](PLAN-M0.md)

## Findings

<!-- gen:summary -->
| Question | Candidate | Reference | Metric | Δ (points) | 95% CI | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|
| RQ1 chunking (BM25) | struct-256 / bm25-raw | ragturk / bm25-raw | answer@512 | +0.94 | [-0.47, +2.43] | 0.9632 | not significant |
| RQ1 chunking (bge-m3) | struct-256 / bge-m3 | ragturk / bge-m3 | answer@512 | +0.71 | [-0.55, +1.96] | 0.6422 | not significant |
| RQ2 sparse | bm25-lemma | bm25-raw | hit@512 | +4.37 | [+3.36, +5.40] | <0.0001 | recommended |
| RQ3 dense | e5 | bge-m3 | hit@512 | +1.23 | [+0.40, +2.06] | 0.0050 | significant, below threshold |
| RQ5 reranker | e5 → bge-reranker-v2-m3 | e5 | hit@512 | +3.52 | [+2.64, +4.39] | <0.0001 | recommended |
| RQ4 C1 vs C0 | hybrid(ctx-bm25-lemma, ctx-e5) → bge-reranker-v2-m3 | hybrid(bm25-lemma, e5) → bge-reranker-v2-m3 | hit@512 | +0.43 | [+0.16, +0.72] | 0.0086 | significant, below threshold |
| RQ4 contextual BM25 | ctx-bm25-lemma | bm25-lemma | hit@512 | +8.20 | [+7.15, +9.21] | <0.0001 | recommended |
<!-- /gen:summary -->

## Setup

```
uv sync
uv run python scripts/download_data.py
uv run pytest
```

## Data and licenses

- Code: Apache-2.0.
- **D1, RAGTurk Wikipedia part** (`metunlp/ragturk`): CC-BY-NC-SA-4.0. Evaluation data derived from it
  (splits, gold spans) is also **NC-SA** and for research use only.
- **D2, Turkish legislation** (`hasankursun/turkish-legislation-corpus`): CC-BY-4.0. Official texts are
  outside copyright under FSEK art. 31.
- Raw data is not committed. `scripts/download_data.py` pins each source to a revision and writes
  `data/MANIFEST.json` with sha256 hashes.

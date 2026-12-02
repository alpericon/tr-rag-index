# tr-rag-index

How much do indexing decisions matter for retrieval-augmented generation (RAG) on long, native Turkish documents?
The decisions studied are:

- chunking;
- Turkish-aware sparse retrieval;
- the embedding model;
- contextual retrieval and late chunking;
- the reranker.

Each technique was chosen on a dev split and then tested once on a held-out test split. Every comparison is paired by
question and tested for significance under a decision rule fixed before the test run.

**Status:**

- D1, the Wikipedia part of RAGTurk, is done: the one-shot test run, end-to-end answer accuracy and the report.
- D2, Turkish legislation, is postponed, so every result here holds for D1 only.

**Read more:**

- **Report: [docs/report.md](docs/report.md)**
- Design: [docs/design.md](docs/design.md) (in Turkish)
- Plans and their results, one per milestone (in Turkish): [PLAN-M0](PLAN-M0.md), then [PLAN-M2](PLAN-M2.md) to
  [PLAN-M6](PLAN-M6.md). M1, the D2 question set, is postponed with D2.

## Findings (D1)

<!-- gen:summary -->
The pre-registered claims on the D1 test set (4,463 questions, all 2,790 documents). A claim is
*recommended* when Δ ≥ +2 points and Holm p < 0.05.

| Question | Candidate | Reference | Metric | Δ (points) | 95% CI | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|
| RQ1 chunking (BM25) | struct-256 / bm25-raw | ragturk / bm25-raw | answer@512 | +0.94 | [-0.47, +2.43] | 0.9632 | not significant |
| RQ1 chunking (bge-m3) | struct-256 / bge-m3 | ragturk / bge-m3 | answer@512 | +0.71 | [-0.55, +1.96] | 0.6422 | not significant |
| RQ2 sparse | bm25-lemma | bm25-raw | hit@512 | +4.37 | [+3.36, +5.40] | <0.0001 | recommended |
| RQ3 dense | e5 | bge-m3 | hit@512 | +1.23 | [+0.40, +2.06] | 0.0050 | significant, below threshold |
| RQ5 reranker | e5 → bge-reranker-v2-m3 | e5 | hit@512 | +3.52 | [+2.64, +4.39] | <0.0001 | recommended |
| RQ4 C1 vs C0 | hybrid(ctx-bm25-lemma, ctx-e5) → bge-reranker-v2-m3 | hybrid(bm25-lemma, e5) → bge-reranker-v2-m3 | hit@512 | +0.43 | [+0.16, +0.72] | 0.0086 | significant, below threshold |
| RQ4 contextual BM25 | ctx-bm25-lemma | bm25-lemma | hit@512 | +8.20 | [+7.15, +9.21] | <0.0001 | recommended |

End to end (500 test questions, a 4B generator, judged answer accuracy):

- C0 (lemmatised BM25 + e5, then a reranker): 56.2%
- C1 (the same over contextual indexes): 57.2%
- the simple baseline: 50.6%

C0 and C1 are both recommended over the baseline, and neither beats the other significantly.
<!-- /gen:summary -->

The numbers in this block and in the report are generated from `results/` by `scripts/build_report.py`. A test fails
if they go stale.

## Setup

```
uv sync
uv run python scripts/download_data.py
uv run pytest
```

Dense retrieval, rerankers and LLM generation run in WSL on a CUDA GPU (`scripts/setup_wsl.sh`,
`scripts/setup_vllm.sh`). The report and figures need only the committed results:

```
uv run python scripts/build_report.py --check
uv run python scripts/make_figures.py
```

The full reproduction steps, including the one-shot test guard, are in [docs/report.md](docs/report.md) §8.

## Data and licenses

- Code: Apache-2.0.
- **D1, RAGTurk Wikipedia part** (`metunlp/ragturk`): CC-BY-NC-SA-4.0. Evaluation data derived from it
  (splits, gold spans) is also **NC-SA** and for research use only.
- **D2, Turkish legislation** (`hasankursun/turkish-legislation-corpus`): CC-BY-4.0. Official texts are
  outside copyright under FSEK art. 31.
- Raw data is not committed. `scripts/download_data.py` pins each source to a revision and writes
  `data/MANIFEST.json` with sha256 hashes.

# Indexing decisions for Turkish RAG: results on D1

<!-- Generated from docs/report.tmpl.md by scripts/build_report.py. Edit the template, not report.md:
     every number below is filled in from results/ and checked by tests/test_report_build.py. -->

This report covers the one-shot test run on **D1 only**, the Wikipedia part of RAGTurk. The second corpus planned in
the design, D2 (Turkish legislation), is postponed, so nothing here claims that a result holds across domains. Every
recommendation reads "on D1".

## 1. Summary

The question: how much do indexing decisions (chunking, Turkish-aware sparse retrieval, the embedding model, a
reranker, contextual retrieval and late chunking) matter for retrieval-augmented generation over long, native Turkish
documents? Each technique was chosen on a dev split, then tested once on a held-out test split of 4,463
questions over all 2,790 documents. A technique is **recommended** only if it improves the metric by at
least 2 points and the Holm-corrected p-value is below 0.05.

On D1, three of the seven pre-registered claims meet that rule:

- Lemmatised BM25 beats plain BM25 by +4.37 points of hit@512.
- A multilingual cross-encoder reranker (bge-reranker-v2-m3) on top of e5 adds +3.52.
- Contextual retrieval, where an LLM writes a short context for every chunk, lifts lemmatised BM25 by +8.20.

The other claims are not recommendations:

- Structure-aware chunking is no better than the corpus's own chunks (not significant).
- e5 over bge-m3 is significant but below the threshold.
- Once a reranker is in place, the pipeline over contextual indexes (C1) beats the same pipeline over plain indexes
  (C0) by only +0.43 points (significant, below threshold).

End to end, with a 4B generator, C0 and C1 answer 56.2% and 57.2% of 500 test questions
correctly, against 50.6% for a simple baseline. Both are recommended over that baseline; neither is significantly
better than the other.

| Question | Candidate | Reference | Metric | Δ (points) | 95% CI | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|
| RQ1 chunking (BM25) | struct-256 / bm25-raw | ragturk / bm25-raw | answer@512 | +0.94 | [-0.47, +2.43] | 0.9632 | not significant |
| RQ1 chunking (bge-m3) | struct-256 / bge-m3 | ragturk / bge-m3 | answer@512 | +0.71 | [-0.55, +1.96] | 0.6422 | not significant |
| RQ2 sparse | bm25-lemma | bm25-raw | hit@512 | +4.37 | [+3.36, +5.40] | <0.0001 | recommended |
| RQ3 dense | e5 | bge-m3 | hit@512 | +1.23 | [+0.40, +2.06] | 0.0050 | significant, below threshold |
| RQ5 reranker | e5 → bge-reranker-v2-m3 | e5 | hit@512 | +3.52 | [+2.64, +4.39] | <0.0001 | recommended |
| RQ4 C1 vs C0 | hybrid(ctx-bm25-lemma, ctx-e5) → bge-reranker-v2-m3 | hybrid(bm25-lemma, e5) → bge-reranker-v2-m3 | hit@512 | +0.43 | [+0.16, +0.72] | 0.0086 | significant, below threshold |
| RQ4 contextual BM25 | ctx-bm25-lemma | bm25-lemma | hit@512 | +8.20 | [+7.15, +9.21] | <0.0001 | recommended |

![Pre-registered claims](figures/primary_claims.png)

*Δ with its 95% paired bootstrap interval; the dashed line is the +2 point threshold. The colour is the decision under
the rule, which also needs Holm p < 0.05.*

## 2. Setup

**Corpus and questions.** D1 is the Wikipedia part of RAGTurk (`metunlp/ragturk`): 2,790 long Turkish
articles, each with two LLM-generated questions. The first question of an article is usually FACTUAL and rests on one
passage. The second is usually INTERPRETATION and rests on two or three adjacent passages. The questions were split
20/80 into dev and test. Every configuration was chosen on dev ([PLAN-M2](../PLAN-M2.md), [PLAN-M3](../PLAN-M3.md),
[PLAN-M4](../PLAN-M4.md)), and the test split was read once ([PLAN-M5](../PLAN-M5.md)). Retrieval always searches
the whole corpus (33,341 chunks for the default `struct-256` chunking).

**Names used in the tables.**

- **Model names** are shortened.
  - Most drop their organisation prefix.
  - e5 is `intfloat/multilingual-e5-large`.
  - `trmteb-turkish-embedding` is `trmteb/turkish-embedding-model`.
  - `seroe/` is kept: its two rerankers are Turkish fine-tunes of base models listed under their own names.
- `bm25-raw`: BM25 on plain tokens.
- `fixed-N`: fixed windows of N tokens; `-o64` adds a 64-token overlap.
- `struct-N`: up to N tokens, split at section headings.
- `a → b`: a's candidates reranked by b.
- `hybrid(a, b)`: a and b fused by reciprocal rank fusion (RRF).
- `bm25-stem` and `bm25-lemma`: BM25 on Snowball stems or on Zeyrek lemmas.
- `ctx-` prefix: the chunk is indexed with its LLM-written context.
- `late-` prefix: the vector comes from late chunking.
- `naive-mean-` prefix: the late-chunking control, the same mean pooling but over the chunk alone.
- `random-doc`: ranks the gold document's chunks randomly.
- `random-corpus`: ranks chunks of the whole corpus randomly.
- `@1024`: the same metric with a 1,024-token budget.

**Gold and metrics.** RAGTurk gives character offsets for the passages a question rests on, so the gold is a set of
character spans that can be scored against any chunking. Retrieved chunks fill a fixed **budget of 512 tokens**
(Qwen3 tokenizer), so large chunks gain no extra text.

- **hit@512**, the main metric: at least half of the gold characters are in the budget.
- **answer@512**: the reference answer, where it occurs verbatim in the gold (1,275 of the
  4,463 test questions, almost all FACTUAL), lies entirely inside the budget. This is the main metric for
  RQ1, because hit structurally favours large chunks (see §6).
- A within-document random baseline, which ranks the gold document's chunks randomly, reaches 53.89
  hit@512 on `struct-256`. Every run on these chunks should be read against that floor.

**Statistics and decision rule.** Comparisons are paired by question:

- an exact McNemar test for the binary metrics;
- a 95% paired bootstrap interval for Δ;
- Holm correction within each table (one table = one family, fixed before the test run).

A candidate is **recommended** if Δ ≥ +2 points and Holm p < 0.05. Other outcomes are reported as:

- **significant, below threshold**: Holm p < 0.05, with Δ between −2 and +2;
- **harmful**: Holm p < 0.05 and Δ ≤ −2;
- **not significant**.

Only "recommended" is a recommendation.

## 3. Results by research question

Each RQ below gives the pre-registered paired table, then the run summaries. The paired tables print Holm p only; the
raw p-values are in `results/m5_test_d1.md`.

### RQ1: chunking

Dev selected structure-aware chunking at 256 tokens (`struct-256`, split on section headings;
[PLAN-M2](../PLAN-M2.md)). The test compares
every chunking against RAGTurk's own chunks (`ragturk`) on answer@512, with BM25 and bge-m3 as retrievers.

- `struct-256` is level with the RAGTurk chunks: +0.94 with BM25 and +0.71 with bge-m3,
  both not significant.
- No chunking is significantly better than RAGTurk's. The closest is `fixed-256-o64` with BM25, at +1.88
  (Holm p 0.1115).
- Large fixed chunks hurt:
  - `fixed-1024`: Δ -7.29 points with BM25 and -19.84 with bge-m3.
  - `fixed-512` with bge-m3: Δ -15.14.
  - The likely cause is that a long chunk pushes the answer past the 512-token budget. With a 1,024-token budget,
    `fixed-1024` with BM25 recovers from 80.94 to 92.08 answer coverage.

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

![RQ1 chunking](figures/rq1_chunking.png)

<details><summary>All RQ1 runs (both retrievers and the random baselines)</summary>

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

</details>

### RQ2: Turkish-aware sparse retrieval

Dev selected lemmatised BM25 ([PLAN-M2](../PLAN-M2.md)). On test:

- **Morphology matters.** Lemmatisation adds +4.37 points of hit@512 and stemming adds +2.82; both
  are recommended.
- **Hybrids with a dense model (RRF with bge-m3)** add +11.76 to +13.69 over plain BM25.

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

### RQ3: embedding models

Dev selected `multilingual-e5-large` (e5; [PLAN-M2](../PLAN-M2.md)). Against bge-m3 on test:

- e5 gains +1.23, which is significant but below the threshold.
- The other models trail bge-m3:
  - Qwen3-Embedding-0.6B: -5.56
  - the two Turkish-specific models: Mursit-Large-TR -9.16 and trmteb -19.18
- A hybrid of lemmatised BM25 and e5 is harmful against e5 alone: Δ -2.98 hit@512. Here, adding the
  weaker sparse ranking pulls the strong dense one down.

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

### RQ5: rerankers

Dev selected `bge-reranker-v2-m3`, reranking the e5 candidates ([PLAN-M3](../PLAN-M3.md)).

- On test it adds +3.52 hit@512 and +4.16 answer@512 (recommended on both).
- Its Turkish fine-tune (seroe) is about as good, at +3.27.
- Qwen3-Reranker-0.6B gains +1.52, below the threshold.
- These rerankers are harmful:
  - the English `ms-marco-MiniLM-L12-v2` reranker, used by the RAGTurk paper: -15.06;
  - the Turkish fine-tune of Qwen3-Reranker: -45.01.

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

### RQ4: contextual retrieval and late chunking

Dev selected C1, the contextual pipeline below ([PLAN-M4](../PLAN-M4.md)).

**Contextual retrieval.** Qwen3-4B writes a short context for every chunk; the context is indexed with the chunk.

- Generating it for all 33,341 chunks took 3.7 hours on one 8 GB laptop GPU.
- It helps BM25 a lot: +8.20 hit@512 and +2.98 answer@512.
- It does not help e5: -0.11 hit and -1.88 answer.
- The hybrid of the two contextual indexes beats the plain hybrid by +3.79 (recommended).

**Late chunking.** Each document is embedded in long windows (512 tokens for e5, the model's limit; up to 8,192 for
bge-m3). The token vectors of each chunk are then mean-pooled. The naive-mean control pools the same way, but over
the chunk embedded alone. bge-m3 itself normally uses its CLS vector, not a mean.

- With e5 it is recommended on hit@512 (+2.85) but harmful on answer@512
  (-12.08).
- With bge-m3 it collapses: Δ -45.15 against bge-m3 and -40.13 against its naive-mean
  control. Switching bge-m3 from CLS to mean pooling alone costs -5.02, so most of the collapse comes
  from the document context.
- The direction of each effect is the same as on dev.
- A dev diagnosis ([PLAN-M4](../PLAN-M4.md)) points to the same cause for both models:
  - Late chunk vectors of one document collapse toward each other. Their within-document cosine is much higher than
    for naive chunks, so the right passage is harder to tell apart inside its document.
  - For bge-m3, ranking across documents also breaks.
  - Neither model was trained to pool spans out of a long-document encoding.

  That fits the e5 pattern: the right document is still found, the exact passage less often.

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

**Full pipelines.** All of them are `struct-256` with bge-reranker-v2-m3:

- **C0**: lemmatised BM25 + e5;
- **C1**: the same hybrid over the contextual indexes;
- **C2** and **C3**: late-e5 variants;
- a **C1 variant** whose reranker also reads the context.

Every pipeline is significantly above C0 on hit@512, and every one is below the threshold:

- C1 by +0.43;
- the late-e5 pipelines by +0.45 and +0.49;
- the context-reading reranker by +1.30 (Holm p 0.0086), the highest hit@512 at
  88.84.

On answer@512 none differs from C0 significantly. The reranker closes most of the gap the components showed.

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

![Pipelines](figures/pipelines_hit.png)

*Point estimates only; the decisions are in the tables above.*

## 4. End to end (Phase 2)

**Setup.**

- Questions: 500 test questions, stratified by category, the same set for every pipeline.
- Generator: Qwen3-4B (AWQ), answering from the budgeted 512-token context.
- Judge: Qwen3-4B-Instruct-2507 (FP8), comparing each answer with the reference. A verdict that cannot be parsed
  counts as wrong.

**Pipelines.**

- **B0**, the simple baseline: `fixed-512` chunks with e5 and no reranker.
- **P1**: `struct-256` + e5 + reranker.
- **P2**: C0.
- **P3**: C1.

| Pipeline | Definition | judge accuracy | FACTUAL | INTERPRETATION | contains answer (eligible) | answered "not found" |
|---|---|---|---|---|---|---|
| B0 | fixed-512 / e5 | 50.6 | 66.0 | 35.2 | 38.4 (125) | 23.0 |
| P1 | struct-256 / e5 → bge-reranker-v2-m3 | 55.0 | 74.4 | 35.6 | 49.6 (125) | 17.0 |
| P2 | struct-256 / hybrid(bm25-lemma, e5) → bge-reranker-v2-m3 | 56.2 | 75.2 | 37.2 | 48.8 (125) | 17.2 |
| P3 | struct-256 / hybrid(ctx-bm25-lemma, ctx-e5) → bge-reranker-v2-m3 | 57.2 | 76.4 | 38.0 | 48.8 (125) | 16.8 |

**Results.**

- P2 and P3 beat B0 by +5.60 and +6.60 points of judged accuracy, and both are recommended.
- P1 reaches 55.0%, a gain of +4.40, which is not significant (Holm p 0.0672).
- P3 over P2 is +1.00, not significant.
- The order of P1, P2 and P3 on judged accuracy is their order on hit@512. Only the gains over B0 are significant,
  though; B0's own retrieval was not run on the test split.

**INTERPRETATION questions.** They stay at 35.2–38.0% for every pipeline. Retrieval is also
weaker on them (C0 hit@512 83.69 vs 90.94 on FACTUAL), but most of that gap is likely the
generator.

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|
| P1 | B0 | 500 | 77 | 55 | +4.40 | [-0.20, +9.00] | 0.0672 | not significant |
| P2 | B0 | 500 | 80 | 52 | +5.60 | [+1.00, +10.00] | 0.0369 | recommended |
| P3 | B0 | 500 | 80 | 47 | +6.60 | [+2.20, +11.00] | 0.0130 | recommended |

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|
| P3 | P2 | 500 | 10 | 5 | +1.00 | [-0.40, +2.60] | 0.3018 | not significant |

![Phase 2 accuracy](figures/phase2_accuracy.png)

**Is the judge reliable?** One person hand-labelled 100 answers, an equal sample from each pipeline,
without seeing which pipeline produced them.

- The judge agrees with the hand labels on 87.0% (Cohen's kappa 0.729), above the
  pre-registered 80% threshold.
- It is slightly stricter than the human: 58.0% vs 63.0% correct.
- The judge is from the same model family as the generator. The labels show no lean in the generator's favour.
- The per-pipeline samples are too small to rank pipelines by hand labels.

| Pipeline | n | human: correct % | judge: correct % |
|---|---|---|---|
| B0 | 25 | 56.0 | 48.0 |
| P1 | 25 | 80.0 | 68.0 |
| P2 | 25 | 60.0 | 60.0 |
| P3 | 25 | 56.0 | 56.0 |

## 5. Recommended pipeline (D1)

The pipeline this study selects for D1 is C0: `struct-256` chunks, a hybrid of lemmatised BM25 and e5, and
bge-reranker-v2-m3. What backs it under the decision rule:

- End to end, C0 (P2) is recommended over the simple baseline.
- Two of its components are recommended on their own: lemmatised over plain BM25, and the reranker over e5 alone.
- Three choices are kept from dev without a test win:
  - `struct-256` is level with RAGTurk's chunks.
  - e5 over bge-m3 is below the threshold.
  - The fusion of BM25 with e5 is harmful without a reranker (-2.98). With the reranker it was not tested as
    a pair: 87.54 hit@512 against 87.39 for e5 → reranker.

Dev selected C1 by the selection rule ([PLAN-M4](../PLAN-M4.md)). On test, C1's gain over C0 is below the threshold.
Preferring the cheaper C0 is our cost judgement, not an outcome of the decision rule; both are recommended over the
baseline.

C0 reaches 87.54 hit@512 and 97.65 answer@512. The contextual version C1 reaches 87.97 and
97.49:

- The difference on hit is +0.43, below the threshold.
- There is no significant difference on answer.
- The cost is 3.7 GPU hours of context generation.

Contextual retrieval pays off clearly at the component level, in BM25 (+8.20). So it would justify C1 only
in a sparse-heavy pipeline, which was not tested.

Other results on D1:

- **Late chunking:** with e5 it is recommended on hit@512 but harmful on answer@512, and its pipelines are below the
  threshold. With bge-m3 it is harmful on both metrics.
- **The English MiniLM reranker** is harmful on both metrics.

## 6. Threats to validity

- **Lexical overlap.** The questions are LLM-generated from the source text, which could favour BM25. The test
  questions were split at the median word overlap with their gold (0.054). The table lists the
  candidate and reference of every primary claim.
  - Every system scores lower on the low-overlap half.
  - BM25 drops much more there than the dense and reranked systems.
  - Within each claim, the two systems keep the same order in both halves, so no ranking rests on the high-overlap
    questions alone.
  - The table is hit@512. For RQ1, which is decided on answer@512, it shows the hit bias toward the larger RAGTurk
    chunks discussed below.
  - Contextual BM25's gain over lemmatised BM25 is larger on the low-overlap half.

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

- **The gold comes from RAGTurk's chunker**, which could favour its own chunks. That is why `ragturk` is the RQ1
  reference: the chunkings are compared against it directly.
- **Hit favours large chunks.** The gold is about as wide as a RAGTurk chunk, so hit asks for half of a wide region,
  which one large chunk covers more easily than several small ones. RQ1 therefore decides on answer@512. RQ2–RQ5
  compare systems on the same chunks, so the bias does not affect them.
- **answer@512 only covers questions whose answer occurs verbatim in the gold** (1,275 of
  4,463, almost all FACTUAL). Those may lean toward short, easy answers. It also leans slightly toward larger
  chunks, because a small chunk can split an answer at its boundary; that is a real cost, not a metric error.

## 7. Deviations and limitations

- **D2 is postponed** (2026-12-02). The legislation corpus and its test run are not done. This report therefore
  cannot say whether a result is general or specific to Wikipedia.
- **The judge fallback.** The pre-registered judge, Qwen3-8B (AWQ), did not fit beside its KV cache on the 8 GB GPU.
  The pre-registered fallback, Qwen3-4B-Instruct-2507, was used ([PLAN-M5](../PLAN-M5.md)). It is from the same model
  family as the generator; the hand labels above measure that risk.
- **The judge parser** reads the verdict by substring. A handful of "partly correct" outputs were therefore counted
  as correct, even though the instructions said to judge them wrong. The count and its effect are in
  [PLAN-M5](../PLAN-M5.md).
- **The same configuration in two RQs.** Some configurations were run separately for two RQs: lemmatised BM25 in
  RQ2 and RQ4, and C0 in RQ5 and RQ4. Their results differ very slightly (for example, tied BM25 scores ordered differently;
  [PLAN-M5](../PLAN-M5.md)). That is why rows such as the two `bm25-lemma` rows in the overlap table, or C0's
  hit@1024, differ in the last digits. No decision is affected.
- **Other limits:**
  - one corpus, with automatically generated questions;
  - one generator and one judge, both 4B;
  - one 8 GB GPU;
  - Phase 2 is limited to 500 questions.
- Every deviation from a plan is listed in that plan's deviation section ([PLAN-M2](../PLAN-M2.md) to
  [PLAN-M6](../PLAN-M6.md)).

## 8. Reproduce

The environment and data:

```
uv sync
uv run python scripts/download_data.py      # pins each source to a revision, writes data/MANIFEST.json
uv run pytest
```

Retrieval with dense models, rerankers and vLLM runs in WSL on a CUDA GPU (`scripts/setup_wsl.sh`,
`scripts/setup_vllm.sh`). The dev experiments are `scripts/run_m2.py`, `run_m3.py` and `run_m4.py`.

The test run is **one-shot**. `scripts/run_m5.py` reads the test split only through a guard
(`src/trrag/eval/testguard.py`), which checks the following:

- `TRRAG_TEST_RUN=1` is set;
- the working tree is clean;
- the first read happens at the frozen tag `m5-prereg`;
- the plan file is unchanged;
- the cached contexts have the hashes recorded in `results/m5/TEST_RUN.json`.

The plan has changed since the run, so the guard now refuses further test reads. That is intended.

This report is generated from the committed results and does not touch the test split:

```
uv run python scripts/build_report.py           # docs/report.md and the README summary
uv run python scripts/build_report.py --check   # exit 1 if either is stale
uv run python scripts/make_figures.py           # docs/figures/*.png
```

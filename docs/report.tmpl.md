# Indexing decisions for Turkish RAG: results on D1

<!-- Generated from docs/report.tmpl.md by scripts/build_report.py. Edit the template, not report.md:
     every number below is filled in from results/ and checked by tests/test_report_build.py. -->

This report covers the one-shot test run on **D1 only**, the Wikipedia part of RAGTurk. The second corpus planned in
the design, D2 (Turkish legislation), is postponed, so nothing here claims that a result holds across domains. Every
recommendation reads "on D1".

## 1. Summary

The question: how much do indexing decisions (chunking, Turkish-aware sparse retrieval, the embedding model, a
reranker, contextual retrieval and late chunking) matter for retrieval-augmented generation over long, native Turkish
documents? Each technique was chosen on a dev split, then tested once on a held-out test split of {{meta.n_test}}
questions over all {{meta.n_docs}} documents. A technique is **recommended** only if it improves the metric by at
least 2 points and the Holm-corrected p-value is below 0.05.

On D1, {{meta.n_primary_recommended}} of the {{meta.n_primary}} pre-registered claims meet that rule:

- Lemmatised BM25 beats plain BM25 by {{rq2.lemma}} points of hit@512.
- A multilingual cross-encoder reranker (bge-reranker-v2-m3) on top of e5 adds {{rq5.bge}}.
- Contextual retrieval, where an LLM writes a short context for every chunk, lifts lemmatised BM25 by {{rq4.ctx_bm25}}.

The other claims are not recommendations:

- Structure-aware chunking is no better than the corpus's own chunks (not significant).
- e5 over bge-m3 is significant but below the threshold.
- Once a reranker is in place, the pipeline over contextual indexes (C1) beats the same pipeline over plain indexes
  (C0) by only {{rq4.c1}} points (significant, below threshold).

End to end, with a 4B generator, C0 and C1 answer {{p2.P2}}% and {{p2.P3}}% of {{meta.n_phase2}} test questions
correctly, against {{p2.B0}}% for a simple baseline. Both are recommended over that baseline; neither is significantly
better than the other.

{{table.primary}}

![Pre-registered claims](figures/primary_claims.png)

*Δ with its 95% paired bootstrap interval; the dashed line is the +2 point threshold. The colour is the decision under
the rule, which also needs Holm p < 0.05.*

## 2. Setup

**Corpus and questions.** D1 is the Wikipedia part of RAGTurk (`metunlp/ragturk`): {{meta.n_docs}} long Turkish
articles, each with two LLM-generated questions. The first question of an article is usually FACTUAL and rests on one
passage. The second is usually INTERPRETATION and rests on two or three adjacent passages. The questions were split
20/80 into dev and test. Every configuration was chosen on dev ([PLAN-M2](../PLAN-M2.md), [PLAN-M3](../PLAN-M3.md),
[PLAN-M4](../PLAN-M4.md)), and the test split was read once ([PLAN-M5](../PLAN-M5.md)). Retrieval always searches
the whole corpus ({{meta.n_chunks}} chunks for the default `struct-256` chunking).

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
- **answer@512**: the reference answer, where it occurs verbatim in the gold ({{meta.n_answer}} of the
  {{meta.n_test}} test questions, almost all FACTUAL), lies entirely inside the budget. This is the main metric for
  RQ1, because hit structurally favours large chunks (see §6).
- A within-document random baseline, which ranks the gold document's chunks randomly, reaches {{random_doc.hit}}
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

- `struct-256` is level with the RAGTurk chunks: {{rq1.bm25.struct}} with BM25 and {{rq1.bge.struct}} with bge-m3,
  both not significant.
- No chunking is significantly better than RAGTurk's. The closest is `fixed-256-o64` with BM25, at {{rq1.bm25.o64}}
  (Holm p {{rq1.bm25.o64.p}}).
- Large fixed chunks hurt:
  - `fixed-1024`: Δ {{rq1.bm25.f1024}} points with BM25 and {{rq1.bge.f1024}} with bge-m3.
  - `fixed-512` with bge-m3: Δ {{rq1.bge.f512}}.
  - The likely cause is that a long chunk pushes the answer past the 512-token budget. With a 1,024-token budget,
    `fixed-1024` with BM25 recovers from {{rq1.f1024.answer512}} to {{rq1.f1024.answer1024}} answer coverage.

{{table.paired.rq1-bm25-raw.answer}}

{{table.paired.rq1-bge-m3.answer}}

![RQ1 chunking](figures/rq1_chunking.png)

<details><summary>All RQ1 runs (both retrievers and the random baselines)</summary>

{{table.runs.rq1}}

</details>

### RQ2: Turkish-aware sparse retrieval

Dev selected lemmatised BM25 ([PLAN-M2](../PLAN-M2.md)). On test:

- **Morphology matters.** Lemmatisation adds {{rq2.lemma}} points of hit@512 and stemming adds {{rq2.stem}}; both
  are recommended.
- **Hybrids with a dense model (RRF with bge-m3)** add {{rq2.hybrid.raw}} to {{rq2.hybrid.lemma}} over plain BM25.

{{table.paired.rq2.hit}}

{{table.runs.rq2}}

### RQ3: embedding models

Dev selected `multilingual-e5-large` (e5; [PLAN-M2](../PLAN-M2.md)). Against bge-m3 on test:

- e5 gains {{rq3.e5}}, which is significant but below the threshold.
- The other models trail bge-m3:
  - Qwen3-Embedding-0.6B: {{rq3.qwen}}
  - the two Turkish-specific models: Mursit-Large-TR {{rq3.mursit}} and trmteb {{rq3.trmteb}}
- A hybrid of lemmatised BM25 and e5 is harmful against e5 alone: Δ {{rq3.hybrid}} hit@512. Here, adding the
  weaker sparse ranking pulls the strong dense one down.

{{table.paired.rq3.hit}}

{{table.paired.rq3-hybrid.hit}}

{{table.paired.rq3-hybrid.answer}}

{{table.runs.rq3}}

### RQ5: rerankers

Dev selected `bge-reranker-v2-m3`, reranking the e5 candidates ([PLAN-M3](../PLAN-M3.md)).

- On test it adds {{rq5.bge}} hit@512 and {{rq5.bge.answer}} answer@512 (recommended on both).
- Its Turkish fine-tune (seroe) is about as good, at {{rq5.seroe_bge}}.
- Qwen3-Reranker-0.6B gains {{rq5.qwen}}, below the threshold.
- These rerankers are harmful:
  - the English `ms-marco-MiniLM-L12-v2` reranker, used by the RAGTurk paper: {{rq5.minilm}};
  - the Turkish fine-tune of Qwen3-Reranker: {{rq5.seroe_qwen}}.

{{table.paired.rq5.hit}}

{{table.paired.rq5.answer}}

{{table.runs.rq5}}

### RQ4: contextual retrieval and late chunking

Dev selected C1, the contextual pipeline below ([PLAN-M4](../PLAN-M4.md)).

**Contextual retrieval.** Qwen3-4B writes a short context for every chunk; the context is indexed with the chunk.

- Generating it for all {{meta.n_contexts}} chunks took {{meta.ctx_hours}} hours on one 8 GB laptop GPU.
- It helps BM25 a lot: {{rq4.ctx_bm25}} hit@512 and {{rq4.ctx_bm25.answer}} answer@512.
- It does not help e5: {{rq4.ctx_e5}} hit and {{rq4.ctx_e5.answer}} answer.
- The hybrid of the two contextual indexes beats the plain hybrid by {{rq4.ctx_hybrid}} ({{rq4.ctx_hybrid.label}}).

**Late chunking.** Each document is embedded in long windows (512 tokens for e5, the model's limit; up to 8,192 for
bge-m3). The token vectors of each chunk are then mean-pooled. The naive-mean control pools the same way, but over
the chunk embedded alone. bge-m3 itself normally uses its CLS vector, not a mean.

- With e5 it is {{rq4.late_e5.label}} on hit@512 ({{rq4.late_e5}}) but harmful on answer@512
  ({{rq4.late_e5.answer}}).
- With bge-m3 it collapses: Δ {{rq4.late_bge}} against bge-m3 and {{rq4.late_bge.naive}} against its naive-mean
  control. Switching bge-m3 from CLS to mean pooling alone costs {{rq4.naive_bge}}, so most of the collapse comes
  from the document context.
- The direction of each effect is the same as on dev.
- A dev diagnosis ([PLAN-M4](../PLAN-M4.md)) points to the same cause for both models:
  - Late chunk vectors of one document collapse toward each other. Their within-document cosine is much higher than
    for naive chunks, so the right passage is harder to tell apart inside its document.
  - For bge-m3, ranking across documents also breaks.
  - Neither model was trained to pool spans out of a long-document encoding.

  That fits the e5 pattern: the right document is still found, the exact passage less often.

{{table.paired.rq4-components.hit}}

{{table.paired.rq4-components.answer}}

{{table.runs.rq4-ctx}}

{{table.runs.rq4-late}}

**Full pipelines.** All of them are `struct-256` with bge-reranker-v2-m3:

- **C0**: lemmatised BM25 + e5;
- **C1**: the same hybrid over the contextual indexes;
- **C2** and **C3**: late-e5 variants;
- a **C1 variant** whose reranker also reads the context.

Every pipeline is significantly above C0 on hit@512, and every one is below the threshold:

- C1 by {{rq4.c1}};
- the late-e5 pipelines by {{rq4.c2}} and {{rq4.c3}};
- the context-reading reranker by {{rq4.rerank_ctx}} (Holm p {{rq4.rerank_ctx.p}}), the highest hit@512 at
  {{rerank_ctx.hit}}.

On answer@512 none differs from C0 significantly. The reranker closes most of the gap the components showed.

{{table.paired.rq4-pipeline.hit}}

{{table.paired.rq4-pipeline.answer}}

{{table.runs.rq4-pipeline}}

![Pipelines](figures/pipelines_hit.png)

*Point estimates only; the decisions are in the tables above.*

## 4. End to end (Phase 2)

**Setup.**

- Questions: {{meta.n_phase2}} test questions, stratified by category, the same set for every pipeline.
- Generator: Qwen3-4B (AWQ), answering from the budgeted 512-token context.
- Judge: Qwen3-4B-Instruct-2507 (FP8), comparing each answer with the reference. A verdict that cannot be parsed
  counts as wrong.

**Pipelines.**

- **B0**, the simple baseline: `fixed-512` chunks with e5 and no reranker.
- **P1**: `struct-256` + e5 + reranker.
- **P2**: C0.
- **P3**: C1.

{{table.phase2}}

**Results.**

- P2 and P3 beat B0 by {{p2.P2.diff}} and {{p2.P3.diff}} points of judged accuracy, and both are recommended.
- P1 reaches {{p2.P1}}%, a gain of {{p2.P1.diff}}, which is not significant (Holm p {{p2.P1.p}}).
- P3 over P2 is {{p2.P3_P2.diff}}, not significant.
- The order of P1, P2 and P3 on judged accuracy is their order on hit@512. Only the gains over B0 are significant,
  though; B0's own retrieval was not run on the test split.

**INTERPRETATION questions.** They stay at {{p2.B0.interp}}–{{p2.P3.interp}}% for every pipeline. Retrieval is also
weaker on them (C0 hit@512 {{c0.hit_interp}} vs {{c0.hit_fact}} on FACTUAL), but most of that gap is likely the
generator.

{{table.phase2.p1-p3-vs-b0}}

{{table.phase2.p3-vs-p2}}

![Phase 2 accuracy](figures/phase2_accuracy.png)

**Is the judge reliable?** One person hand-labelled {{meta.n_labels}} answers, an equal sample from each pipeline,
without seeing which pipeline produced them.

- The judge agrees with the hand labels on {{meta.agreement}}% (Cohen's kappa {{meta.kappa}}), above the
  pre-registered 80% threshold.
- It is slightly stricter than the human: {{meta.labels_judge_pct}}% vs {{meta.labels_human_pct}}% correct.
- The judge is from the same model family as the generator. The labels show no lean in the generator's favour.
- The per-pipeline samples are too small to rank pipelines by hand labels.

{{table.labels}}

## 5. Recommended pipeline (D1)

The pipeline this study selects for D1 is C0: `struct-256` chunks, a hybrid of lemmatised BM25 and e5, and
bge-reranker-v2-m3. What backs it under the decision rule:

- End to end, C0 (P2) is recommended over the simple baseline.
- Two of its components are recommended on their own: lemmatised over plain BM25, and the reranker over e5 alone.
- Three choices are kept from dev without a test win:
  - `struct-256` is level with RAGTurk's chunks.
  - e5 over bge-m3 is below the threshold.
  - The fusion of BM25 with e5 is harmful without a reranker ({{rq3.hybrid}}). With the reranker it was not tested as
    a pair: {{c0.hit}} hit@512 against {{rq5.bge.hit}} for e5 → reranker.

Dev selected C1 by the selection rule ([PLAN-M4](../PLAN-M4.md)). On test, C1's gain over C0 is below the threshold.
Preferring the cheaper C0 is our cost judgement, not an outcome of the decision rule; both are recommended over the
baseline.

C0 reaches {{c0.hit}} hit@512 and {{c0.answer}} answer@512. The contextual version C1 reaches {{c1.hit}} and
{{c1.answer}}:

- The difference on hit is {{rq4.c1}}, below the threshold.
- There is no significant difference on answer.
- The cost is {{meta.ctx_hours}} GPU hours of context generation.

Contextual retrieval pays off clearly at the component level, in BM25 ({{rq4.ctx_bm25}}). So it would justify C1 only
in a sparse-heavy pipeline, which was not tested.

Other results on D1:

- **Late chunking:** with e5 it is recommended on hit@512 but harmful on answer@512, and its pipelines are below the
  threshold. With bge-m3 it is harmful on both metrics.
- **The English MiniLM reranker** is harmful on both metrics.

## 6. Threats to validity

- **Lexical overlap.** The questions are LLM-generated from the source text, which could favour BM25. The test
  questions were split at the median word overlap with their gold ({{meta.overlap_median}}). The table lists the
  candidate and reference of every primary claim.
  - Every system scores lower on the low-overlap half.
  - BM25 drops much more there than the dense and reranked systems.
  - Within each claim, the two systems keep the same order in both halves, so no ranking rests on the high-overlap
    questions alone.
  - The table is hit@512. For RQ1, which is decided on answer@512, it shows the hit bias toward the larger RAGTurk
    chunks discussed below.
  - Contextual BM25's gain over lemmatised BM25 is larger on the low-overlap half.

{{table.overlap}}

- **The gold comes from RAGTurk's chunker**, which could favour its own chunks. That is why `ragturk` is the RQ1
  reference: the chunkings are compared against it directly.
- **Hit favours large chunks.** The gold is about as wide as a RAGTurk chunk, so hit asks for half of a wide region,
  which one large chunk covers more easily than several small ones. RQ1 therefore decides on answer@512. RQ2–RQ5
  compare systems on the same chunks, so the bias does not affect them.
- **answer@512 only covers questions whose answer occurs verbatim in the gold** ({{meta.n_answer}} of
  {{meta.n_test}}, almost all FACTUAL). Those may lean toward short, easy answers. It also leans slightly toward larger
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
  - Phase 2 is limited to {{meta.n_phase2}} questions.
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

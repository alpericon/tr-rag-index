# Indexing decisions for Turkish RAG: results on D1

<!-- Generated from docs/report.tmpl.md by scripts/build_report.py; edit the template, not report.md. -->

## Summary

{{table.primary}}

## Results by research question

### RQ1 chunking

{{table.paired.rq1-bm25-raw.answer}}

{{table.paired.rq1-bge-m3.answer}}

{{table.runs.rq1}}

### RQ2 sparse retrieval

{{table.paired.rq2.hit}}

{{table.runs.rq2}}

### RQ3 dense retrieval

{{table.paired.rq3.hit}}

{{table.paired.rq3-hybrid.hit}}

{{table.paired.rq3-hybrid.answer}}

{{table.runs.rq3}}

### RQ5 rerankers

{{table.paired.rq5.hit}}

{{table.paired.rq5.answer}}

{{table.runs.rq5}}

### RQ4 contextual retrieval and late chunking

{{table.paired.rq4-components.hit}}

{{table.paired.rq4-components.answer}}

{{table.runs.rq4-ctx}}

{{table.runs.rq4-late}}

{{table.paired.rq4-pipeline.hit}}

{{table.paired.rq4-pipeline.answer}}

{{table.runs.rq4-pipeline}}

## End to end (Phase 2)

{{table.phase2}}

{{table.phase2.p1-p3-vs-b0}}

{{table.phase2.p3-vs-p2}}

{{table.labels}}

## Threats to validity

{{table.overlap}}

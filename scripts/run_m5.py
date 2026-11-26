"""M5: the one-shot D1 test run of the M2–M4 comparisons (PLAN-M5 T2, T8).

  TRRAG_TEST_RUN=1 python scripts/run_m5.py rq1|rq2|rq3|rq5|rq4-ctx|rq4-late|rq4-pipeline
  TRRAG_TEST_RUN=1 python scripts/run_m5.py report   # results/m5_test_d1.md (overlap halves read the questions)

The runs are the M2–M4 runners with run_m2.SPLIT = "test" and output in results/m5/<rq>/. Reading test questions
goes through the one-shot guard (trrag.eval.testguard): TRRAG_TEST_RUN=1, a clean tree, the recorded commit and
an unchanged plan. A finished run is skipped on resume and never overwritten. Configurations are the dev
selections (results/m2/selection.json, late-e5 from M4); nothing is re-selected on test.
"""
import argparse
import json
import statistics
from pathlib import Path

import run_m2 as m2
import run_m3 as m3
import run_m4 as m4

from trrag.experiment import lexical_overlap
from trrag.m5 import BGE_RR, E5, FAMILIES, PRIMARY, S256
from trrag.retrieval.rerank import RERANKERS, config_name

ROOT = m2.ROOT
OUT = ROOT / "results" / "m5"
METRIC_LABEL = {"hit": "hit@512", "answer_in_context": "answer@512"}


def use_test_split():
    m2.SPLIT = "test"
    m2.OUT = m3.OUT = m4.OUT = OUT


def done(rq, chunking, name):
    return m2.result_paths(OUT / rq, chunking, name)[1].exists()


RQ5_CONFIGS = [(E5, None), *((E5, r) for r in RERANKERS), (f"hybrid:bm25-lemma+{E5}", BGE_RR)]


def planned_runs():
    """Every (rq, chunking, name) the test run produces: the dev runs of M2–M4 with the dev selections fixed."""
    runs = [("rq1", c, r) for c in m2.CHUNKINGS for r in [*m2.RQ1_RETRIEVERS, *m2.BASELINES]]
    runs += [("rq2", S256, r) for r in [*m2.RQ2_RETRIEVERS, *m2.BASELINES]]
    runs += [("rq3", S256, r) for r in [*m2.DENSE, "bm25-lemma", f"hybrid:bm25-lemma+{E5}"]]  # + rq3-hybrid
    runs += [("rq5", S256, config_name(p, r)) for p, r in RQ5_CONFIGS]
    runs += [("rq4-ctx", S256, n) for n in m4.CTX_RUNS] + [("rq4-late", S256, n) for n in m4.LATE_RUNS]
    names, reranker = m4.pipeline_configs(m4.DEV_LATE)
    runs += [("rq4-pipeline", S256, n) for n in names]
    runs.append(("rq4-pipeline", S256, f"hybrid:ctx-bm25-lemma+ctx-e5+rerank-ctx:{reranker}"))
    return list(dict.fromkeys(runs))


def run(cmd):
    use_test_split()
    todo = [k for k in planned_runs() if k[0] == cmd and not done(*k)]
    if not todo:
        print(f"{cmd}: all test runs finished")
        return
    if cmd == "rq1":
        for c in dict.fromkeys(k[1] for k in todo):
            m2.run_grid("rq1", [c], [k[2] for k in todo if k[1] == c], 0)
    elif cmd in ("rq2", "rq3"):
        m2.run_grid(cmd, [S256], [k[2] for k in todo], 0)
    elif cmd == "rq5":
        m3.run([(p, r) for p, r in RQ5_CONFIGS if ("rq5", S256, config_name(p, r)) in todo], 0)
    elif cmd in ("rq4-ctx", "rq4-late"):
        m4.run_names(cmd, [k[2] for k in todo], 0, with_ctx=cmd == "rq4-ctx")
    elif cmd == "rq4-pipeline":
        m4.run_pipeline(0, skip=lambda name: done("rq4-pipeline", S256, name))


# ---------------------------------------------------------------- report


def load_all():
    """{(rq, chunking, name): records}, {(rq, chunking, name): summary} for every finished test run."""
    records, summaries = {}, {}
    for rq in ("rq1", "rq2", "rq3", "rq5", "rq4-ctx", "rq4-late", "rq4-pipeline"):
        if not (OUT / rq).exists():
            continue
        s, r = m2.load_results(rq, base=OUT)
        for (c, n), v in s.items():
            summaries[(rq, c, n)] = v
            records[(rq, c, n)] = r[(c, n)]
    return records, summaries


def fmt(key):
    rq, c, n = key
    return f"{c} / {n}" if rq == "rq1" else n


def family_table(records, fam, metric):
    from trrag.m5 import family_rows

    rows = family_rows(records, fam, metric)
    lines = ["| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p | p (Holm) | Decision |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {fmt(r['candidate'])} | {fmt(r['reference'])} | {r['n']} | {r['wins']} | {r['losses']} "
                     f"| {r['diff']:+.2f} | [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | {r['p']:.4f} "
                     f"| {r['p_holm']:.4f} | {r['label']} |")
    return rows, lines


def overlap_halves(records_by_key, keys):
    """hit@512 in the low- and high-overlap halves of the test questions (design §4 validity threat)."""
    docs, _, test = m2.load_split("test")
    ov = {q.qid: lexical_overlap(q.text, " ".join(docs[q.doc_id].text[g.start:g.end] for g in q.gold)) for q in test}
    med = statistics.median(ov.values())
    lines = [f"Median word-Jaccard overlap {med:.3f}.", "", "| Run | low-overlap hit@512 | high-overlap hit@512 |",
             "|---|---|---|"]
    for k in keys:
        lo = [r["hit"] for r in records_by_key[k] if ov[r["qid"]] <= med]
        hi = [r["hit"] for r in records_by_key[k] if ov[r["qid"]] > med]
        lines.append(f"| {fmt(k)} | {100 * statistics.fmean(lo):.2f} ({len(lo)}) | {100 * statistics.fmean(hi):.2f} ({len(hi)}) |")
    return lines


def report():
    records, summaries = load_all()
    missing = sorted({k for f in FAMILIES.values() for p in f["pairs"] for k in p if k not in records})
    if missing:
        raise SystemExit(f"test runs missing: {missing[:5]} ... ({len(missing)})")
    corpora = {(s["meta"].get("corpus", "full"), s["meta"]["n_chunks"]) for k, s in summaries.items()
               if k[1] == S256 and "n_chunks" in s["meta"]}  # rq5 summaries carry no chunk count
    if len(corpora) != 1:
        raise SystemExit(f"struct-256 test runs come from different corpora: {sorted(corpora)}")
    any_s = next(iter(summaries.values()))["ALL"]
    rows_by_family = {}
    body = []
    for name, fam in FAMILIES.items():
        for metric in fam["metrics"]:
            rows, lines = family_table(records, fam, metric)
            rows_by_family[(name, metric)] = rows
            body += ["", f"### {name}: paired {METRIC_LABEL[metric]} (Holm within this table)", "", *lines]
    head = [
        "# M5 test run on D1 (one-shot)",
        "",
        f"Test: {any_s['n']} questions; answer@512 eligible: {any_s['n_answer']}. Corpus: D1, all 2,790 documents.",
        "Decision rule (design §4, pre-registered in PLAN-M5): recommended iff Δ ≥ +2 points and Holm p < 0.05.",
        "All conclusions are for D1 only; D2 follows in M5b. Run commit: see `results/m5/TEST_RUN.json`.",
        "",
        "## Primary claims (the dev selections on test)",
        "",
        "| RQ | Candidate | Reference | Metric | Δ (points) | 95% CI | p (Holm) | Decision |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for fam, pair in PRIMARY:
        metric = FAMILIES[fam]["metrics"][0]
        r = next(x for x in rows_by_family[(fam, metric)] if (x["candidate"], x["reference"]) == pair)
        head.append(f"| {fam} | {fmt(pair[0])} | {fmt(pair[1])} | {METRIC_LABEL[metric]} | {r['diff']:+.2f} "
                    f"| [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | {r['p_holm']:.4f} | {r['label']} |")
    tables = ["", "## Runs", ""]
    for rq, title in (("rq1", "RQ1 chunking"), ("rq2", "RQ2 sparse"), ("rq3", "RQ3 dense"), ("rq5", "RQ5 rerankers"),
                      ("rq4-ctx", "RQ4 contextual"), ("rq4-late", "RQ4 late chunking"), ("rq4-pipeline", "RQ4 pipelines")):
        keys = [k for k in summaries if k[0] == rq]
        tables += [f"### {title}", "", *m2.table([(k[1], k[2]) for k in keys], {(k[1], k[2]): summaries[k] for k in keys},
                                                 "Chunking"), ""]
    overlap = ["", "## Lexical overlap halves, primary candidates and references (design §4)", "",
               *overlap_halves(records, list(dict.fromkeys(k for _, p in PRIMARY for k in p)))]
    lines = head + body + tables + overlap
    (ROOT / "results" / "m5_test_d1.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rq1", "rq2", "rq3", "rq5", "rq4-ctx", "rq4-late", "rq4-pipeline", "report"])
    a = ap.parse_args()
    if a.cmd == "report":
        use_test_split()  # the overlap halves read the test questions, through the guard
        report()
    else:
        run(a.cmd)


if __name__ == "__main__":
    main()

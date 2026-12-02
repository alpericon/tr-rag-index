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


# ---------------------------------------------------------------- Phase 2 (PLAN-M5 "Faz 2")

PIPELINES = {  # name -> (chunking, pool, reranker)
    "B0": ("fixed-512", "e5", None),
    "P1": (S256, "e5", BGE_RR),
    "P2": (S256, "hybrid:bm25-lemma+e5", BGE_RR),  # C0
    "P3": (S256, "hybrid:ctx-bm25-lemma+ctx-e5", BGE_RR),  # C1, the M5 configuration
}
PHASE2_N = 500
LABELS_PER_PIPELINE = 25


def phase2_dir(split):
    """Test artefacts are results; the dev smoke stays in the (git-ignored) cache."""
    return OUT / "phase2" if split == "test" else m2.CACHE / "m5" / "phase2-dev"


def phase2_prompts(split, n):
    from collections import defaultdict

    from trrag.answer import answer_prompt, context_passages, stratified_sample
    from trrag.eval.tokens import qwen_token_offsets
    from trrag.retrieval.rerank import make_reranker, rerank

    if split == "test":
        use_test_split()
        m2.guard_output(phase2_dir(split) / "prompts.jsonl")  # one shot: never rebuilt
    c = m4.load("full", 0)  # struct-256 over the whole D1 corpus, questions of the split
    sample = stratified_sample(c["dev"], n, m2.SEED)
    c["dev"] = sample
    ranker = m4.Ranker(c, m4.contextual_texts(c["texts"], m4.load_contexts(c)))
    spans_by = {S256: (c["spans"], c["texts"])}
    f_spans = m2.chunk_corpus("fixed-512", c["docs"], defaultdict(list), c["offsets"])
    spans_by["fixed-512"] = (f_spans, [c["doc_texts"][s.doc_id][s.start:s.end] for s in f_spans])
    rankings = {"B0": m2.rank(E5, *spans_by["fixed-512"], sample, {})[0]}
    pools = {p: ranker(PIPELINES[p][1])[0] for p in ("P1", "P2", "P3")}
    m2._ENCODERS.clear()
    scorer = make_reranker(BGE_RR, batch_size=32)
    queries = {q.qid: q.text for q in sample}
    top_n = m4.selection()["m4_base_params"]["top_n"]
    for p, pool in pools.items():
        rankings[p] = rerank(pool, queries, c["texts"], scorer, top_n)  # the reranker sees the plain chunk
    tok = qwen_token_offsets()
    d = phase2_dir(split)
    d.mkdir(parents=True, exist_ok=True)
    with (d / "prompts.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for p in PIPELINES:
            spans = spans_by[PIPELINES[p][0]][0]
            for q in sample:
                passages = context_passages([spans[i] for i in rankings[p][q.qid]], 512, c["doc_texts"], tok)
                rid = f"{p}|{q.qid}"
                f.write(json.dumps({"id": rid, "doc_id": rid, "prompt": answer_prompt(q.text, passages)},
                                   ensure_ascii=False) + "\n")
    qinfo = {q.qid: {"category": q.category, "question": q.text, "reference": q.answer,
                     "eligible": bool(q.answer_spans)} for q in sample}
    (d / "questions.json").write_text(json.dumps(qinfo, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {d / 'prompts.jsonl'}: {len(PIPELINES)} pipelines x {len(sample)} questions")


def _generated(path):
    return {r["id"]: r["context"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def phase2_judge_prompts(split):
    from trrag.answer import judge_prompt

    d = phase2_dir(split)
    qinfo = json.loads((d / "questions.json").read_text(encoding="utf-8"))
    answers = _generated(d / "answers.jsonl")
    with (d / "judge_prompts.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for rid in sorted(answers):
            qid = rid.split("|", 1)[1]
            f.write(json.dumps({"id": rid, "doc_id": rid, "prompt": judge_prompt(
                qinfo[qid]["question"], qinfo[qid]["reference"], answers[rid])}, ensure_ascii=False) + "\n")


def phase2_report(split):
    from trrag.answer import cohen_kappa, label_sheet, parse_judge, phase2_records, phase2_summary, read_labels
    from trrag.m5 import family_rows

    d = phase2_dir(split)
    qinfo = json.loads((d / "questions.json").read_text(encoding="utf-8"))
    answers, verdicts = _generated(d / "answers.jsonl"), _generated(d / "judge.jsonl")
    per = {p: {rid.split("|", 1)[1]: a for rid, a in answers.items() if rid.startswith(p + "|")} for p in PIPELINES}
    ver = {p: {rid.split("|", 1)[1]: v for rid, v in verdicts.items() if rid.startswith(p + "|")} for p in PIPELINES}
    records = {("phase2", "", p): phase2_records(qinfo, per[p], ver[p]) for p in PIPELINES}
    lines = [f"# M5 Phase 2 ({split}): answer accuracy end to end", "",
             f"{len(qinfo)} questions (stratified by category), generator Qwen3-4B-AWQ on the budgeted 512-token "
             "context; judge and settings in the generation meta files. Unparsable verdicts count as wrong.", "",
             "| Pipeline | Definition | **judge** | judge FACT | judge INTERP | unparsable | contains (eligible) | token-F1 | not found |",
             "|---|---|---|---|---|---|---|---|---|"]
    for p, (ch, pool, rr) in PIPELINES.items():
        s = phase2_summary(records[("phase2", "", p)])
        lines.append(f"| {p} | {ch} / {config_name(pool, rr)} | **{s['ALL']['judge']}** | {s['FACTUAL']['judge']} "
                     f"| {s['INTERPRETATION']['judge']} | {s['ALL']['unparsable']} | {s['ALL']['contains']} "
                     f"({s['ALL']['n_eligible']}) | {s['ALL']['f1']} | {s['ALL']['not_found']} |")
    for title, fam in (("P1–P3 vs B0", [("P1", "B0"), ("P2", "B0"), ("P3", "B0")]), ("P3 vs P2", [("P3", "P2")])):
        rows = family_rows(records, {"pairs": [(("phase2", "", a), ("phase2", "", b)) for a, b in fam]}, "judge")
        lines += ["", f"## Paired judge accuracy, {title} (Holm within this table)", "",
                  "| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p | p (Holm) | Decision |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(f"| {r['candidate'][2]} | {r['reference'][2]} | {r['n']} | {r['wins']} | {r['losses']} "
                         f"| {r['diff']:+.2f} | [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | {r['p']:.4f} "
                         f"| {r['p_holm']:.4f} | {r['label']} |")
    sheet_path, key_path = d / "labels.csv", m2.CACHE / "m5" / f"label_key_{split}.json"
    if not sheet_path.exists():
        sheet, key = label_sheet(per, {q: (v["question"], v["reference"]) for q, v in qinfo.items()},
                                 LABELS_PER_PIPELINE, m2.SEED)
        sheet_path.write_text(sheet, encoding="utf-8-sig")  # Excel opens UTF-8 with a BOM correctly
        key_path.parent.mkdir(parents=True, exist_ok=True)
        key_path.write_text(json.dumps(key, indent=1) + "\n", encoding="utf-8")
        lines += ["", f"Hand labels: fill the `etiket` column of `{sheet_path.name}` with D or Y."]
    else:
        key = json.loads(key_path.read_text(encoding="utf-8"))
        try:
            human = read_labels(sheet_path.read_text(encoding="utf-8-sig"))
        except ValueError as e:
            human = None
            lines += ["", f"Hand labels incomplete: {e}"]
        if human is not None:
            ids = sorted(human)
            j = [bool(parse_judge(ver[key[i][0]][key[i][1]])) for i in ids]
            h = [human[i] for i in ids]
            agree = 100 * sum(x == y for x, y in zip(j, h)) / len(ids)
            reliable = agree >= 80
            lines += ["", "## Judge vs hand labels", "",
                      f"{len(ids)} answers: agreement {agree:.1f}%, Cohen's kappa {cohen_kappa(j, h):.3f}. "
                      f"Pre-registered threshold 80%: **{'reliable' if reliable else 'NOT reliable'}**.", "",
                      "| Pipeline | n | human-correct % | judge-correct % |", "|---|---|---|---|"]
            for p in PIPELINES:
                sel = [i for i in ids if key[i][0] == p]
                lines.append(f"| {p} | {len(sel)} | {100 * sum(human[i] for i in sel) / len(sel):.1f} "
                             f"| {100 * sum(bool(parse_judge(ver[p][key[i][1]])) for i in sel) / len(sel):.1f} |")
    out = (ROOT / "results" / "m5_phase2.md") if split == "test" else d / "phase2_dev.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rq1", "rq2", "rq3", "rq5", "rq4-ctx", "rq4-late", "rq4-pipeline", "report",
                                    "phase2-prompts", "phase2-judge-prompts", "phase2-report"])
    ap.add_argument("--split", choices=["dev", "test"], default="test", help="Phase 2: dev for the smoke test")
    ap.add_argument("--n", type=int, default=PHASE2_N, help="Phase 2 questions (the plan fixes 500 on test)")
    a = ap.parse_args()
    if a.cmd.startswith("phase2") and a.split == "test" and a.n != PHASE2_N:
        raise SystemExit(f"the test Phase 2 uses the pre-registered {PHASE2_N} questions")
    if a.cmd == "report":
        use_test_split()  # the overlap halves read the test questions, through the guard
        report()
    elif a.cmd == "phase2-prompts":
        phase2_prompts(a.split, a.n)
    elif a.cmd == "phase2-judge-prompts":
        phase2_judge_prompts(a.split)
    elif a.cmd == "phase2-report":
        phase2_report(a.split)
    else:
        run(a.cmd)


if __name__ == "__main__":
    main()

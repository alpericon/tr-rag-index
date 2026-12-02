"""M6 report values (PLAN-M6 T1): rendering, formatting, parsing, and agreement with the committed M5 results."""
import json
from pathlib import Path

import pytest

from trrag import report as R
from trrag.answer import cohen_kappa, parse_judge, phase2_records, phase2_summary, read_labels
from trrag.m5 import FAMILIES, PRIMARY, RERANK_CTX, family_rows

ROOT = Path(__file__).resolve().parents[1]
C0 = "hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3"


def test_render_fills_placeholders():
    assert R.render("a {{x}} b {{ y }} {{x}}", {"x": "1", "y": "2"}) == "a 1 b 2 1"


def test_render_refuses_a_missing_key():
    with pytest.raises(KeyError, match="z"):
        R.render("{{z}}", {})


def test_render_refuses_an_unused_key():
    with pytest.raises(KeyError, match="never used.*y"):
        R.render("{{x}}", {"x": "1", "y": "2"})


@pytest.mark.parametrize("bad", ["{{}}", "{{x}", "{{ x", "x}}"])
def test_render_refuses_malformed_placeholders(bad):
    with pytest.raises(ValueError, match="malformed"):
        R.render(bad, {})


def test_number_formats():
    assert R.signed(4.371) == "+4.37"
    assert R.signed(-0.111) == "-0.11"
    assert R.ci((3.36, 5.4)) == "[+3.36, +5.40]"
    assert R.pval(0.0) == "<0.0001"
    assert R.pval(0.1115) == "0.1115"


def test_short_names():
    assert R.short("intfloat/multilingual-e5-large+rerank:BAAI/bge-reranker-v2-m3") == "e5 → bge-reranker-v2-m3"
    assert R.short("hybrid:bm25-lemma+e5") == "hybrid(bm25-lemma, e5)"
    assert R.short(RERANK_CTX) == "hybrid(ctx-bm25-lemma, ctx-e5) → bge-reranker-v2-m3 (reads the context)"
    assert R.short("e5+rerank:cross-encoder/ms-marco-MiniLM-L12-v2") == "e5 → ms-marco-MiniLM-L12-v2"
    assert R.short("struct-256 / bm25-raw") == "struct-256 / bm25-raw"


SMALL_MD = """# T

### rq2: paired hit@512 (Holm within this table)

| Candidate | Reference | n | wins | losses | Δ (points) | 95% CI | p | p (Holm) | Decision |
|---|---|---|---|---|---|---|---|---|---|
| bm25-lemma | bm25-raw | 10 | 3 | 1 | +2.00 | [-1.00, +5.00] | 0.6250 | 0.6250 | anlamlı değil |

## Runs

| A | **b** |
|---|---|
| x | **1.5** |
"""


def test_paired_tables_parse():
    rows = R.paired_tables(SMALL_MD)
    assert list(rows) == [("rq2", "hit")]
    assert rows[("rq2", "hit")] == [{"candidate": "bm25-lemma", "reference": "bm25-raw", "n": 10, "wins": 3,
                                     "losses": 1, "diff": 2.0, "ci": (-1.0, 5.0), "p": 0.625, "p_holm": 0.625,
                                     "label": "anlamlı değil"}]


def test_md_sections_strip_bold():
    assert R.md_sections(SMALL_MD)["Runs"] == [{"A": "x", "b": "1.5"}]


def test_paired_md_is_english():
    table = R.paired_md(R.paired_tables(SMALL_MD)[("rq2", "hit")])
    assert "not significant" in table and "anlamlı" not in table
    assert "| bm25-lemma | bm25-raw | 10 | 3 | 1 | +2.00 | [-1.00, +5.00] | 0.6250 | not significant |" in table


# ---------------------------------------------------------------- the committed M5 results


@pytest.fixture(scope="module")
def res():
    return R.load(ROOT)


def test_values_agree_with_the_m5_reports(res):
    assert R.resolve(res, ("paired", "rq2", "hit", "bm25-lemma", "bm25-raw", "diff")) == "+4.37"
    assert R.resolve(res, ("paired", "rq2", "hit", "bm25-lemma", "bm25-raw", "label")) == "recommended"
    assert R.resolve(res, ("run", "rq4-pipeline", "struct-256", C0, "ALL", "hit")) == "87.54"
    assert R.resolve(res, ("phase2", "P3", "judge")) == "57.2"
    assert R.resolve(res, ("meta", "agreement")) == "87.0"
    assert R.resolve(res, ("meta", "kappa")) == "0.729"
    assert R.resolve(res, ("meta", "n_test")) == "4,463"


def test_primary_claims(res):
    rows = R.primary(res)
    assert len(rows) == 7
    assert [r["label"] for _, r in rows].count("önerilir") == 3


def test_all_values_resolve_to_strings(res):
    v = R.values(res)
    assert v and all(isinstance(x, str) and x for x in v.values())
    assert "table.primary" in v and "table.phase2" in v


def test_overlap_rows_follow_the_primary_keys(res):
    keys = list(dict.fromkeys(k for _, p in PRIMARY for k in p))
    assert [r["rq"] for r in res["overlap"]["rows"]] == [k[0] for k in keys]


def _records(base):
    out = {}
    for rq in R.RQ_DIRS:
        for p in sorted((base / rq).glob("*.summary.json")):
            meta = json.loads(p.read_text(encoding="utf-8"))["meta"]
            lines = p.with_name(p.name.replace(".summary.json", ".jsonl")).read_text(encoding="utf-8").splitlines()
            out[(rq, meta["chunking"], meta["retriever"])] = [json.loads(x) for x in lines]
    return out


def _bootstrap_free(row):
    return (row["n"], row["wins"], row["losses"], f"{row['diff']:+.2f}", f"{row['p']:.4f}", f"{row['p_holm']:.4f}",
            row["label"])


def test_paired_tables_match_the_records(res):
    """Every paired column that does not depend on the bootstrap, recomputed from the jsonl records."""
    records = _records(ROOT / "results" / "m5")
    assert set(res["paired"]) == {(n, m) for n, f in FAMILIES.items() for m in f["metrics"]}
    for name, fam in FAMILIES.items():
        for metric in fam["metrics"]:
            got = [(R.display(r["candidate"]), R.display(r["reference"]), *_bootstrap_free(r))
                   for r in family_rows(records, fam, metric, n_boot=1)]
            want = [(r["candidate"], r["reference"], *_bootstrap_free(r)) for r in res["paired"][(name, metric)]]
            assert got == want


def test_phase2_matches_the_raw_files(res):
    d = ROOT / "results" / "m5" / "phase2"
    qinfo = json.loads((d / "questions.json").read_text(encoding="utf-8"))

    def gen(name):
        return {r["id"]: r["context"] for r in map(json.loads, (d / name).read_text(encoding="utf-8").splitlines())}

    answers, verdicts = gen("answers.jsonl"), gen("judge.jsonl")
    pipes = ["B0", "P1", "P2", "P3"]
    split = {p: ({k.split("|", 1)[1]: v for k, v in answers.items() if k.startswith(p + "|")},
                 {k.split("|", 1)[1]: v for k, v in verdicts.items() if k.startswith(p + "|")}) for p in pipes}
    records = {("phase2", "", p): phase2_records(qinfo, *split[p]) for p in pipes}
    for p in pipes:
        s = phase2_summary(records[("phase2", "", p)])
        assert R.resolve(res, ("phase2", p, "judge")) == f"{s['ALL']['judge']:.1f}"
        assert R.resolve(res, ("phase2", p, "fact")) == f"{s['FACTUAL']['judge']:.1f}"
        assert R.resolve(res, ("phase2", p, "interp")) == f"{s['INTERPRETATION']['judge']:.1f}"
        row = res["phase2"]["pipelines"][p]
        assert row["contains (eligible)"] == f"{s['ALL']['contains']} ({s['ALL']['n_eligible']})"
        assert float(row["not found"]) == s["ALL"]["not_found"]
    assert res["phase2"]["n_questions"] == len(qinfo)
    fams = {"p1-p3-vs-b0": [("P1", "B0"), ("P2", "B0"), ("P3", "B0")], "p3-vs-p2": [("P3", "P2")]}
    for slug, pairs in fams.items():
        got = family_rows(records, {"pairs": [(("phase2", "", a), ("phase2", "", b)) for a, b in pairs]}, "judge",
                          n_boot=1)
        assert [(r["candidate"][2], r["reference"][2], *_bootstrap_free(r)) for r in got] == [
            (r["candidate"], r["reference"], *_bootstrap_free(r)) for r in res["phase2"]["paired"][slug]]
    key = json.loads((d / "label_key.json").read_text(encoding="utf-8"))
    human = read_labels((d / "labels.csv").read_text(encoding="utf-8-sig"))
    ids = sorted(human)
    j = [bool(parse_judge(split[key[i][0]][1][key[i][1]])) for i in ids]
    h = [human[i] for i in ids]
    assert R.resolve(res, ("meta", "agreement")) == f"{100 * sum(x == y for x, y in zip(j, h)) / len(ids):.1f}"
    assert R.resolve(res, ("meta", "kappa")) == f"{cohen_kappa(j, h):.3f}"
    assert res["phase2"]["n_labels"] == len(ids)
    for row in res["phase2"]["labels"]:
        sel = [n for n, i in enumerate(ids) if key[i][0] == row["Pipeline"]]
        assert int(row["n"]) == len(sel)
        assert row["human-correct %"] == f"{100 * sum(h[n] for n in sel) / len(sel):.1f}"
        assert row["judge-correct %"] == f"{100 * sum(j[n] for n in sel) / len(sel):.1f}"


# ---------------------------------------------------------------- figure data (PLAN-M6 T3)


def test_fig_primary(res):
    rows = R.fig_primary(res)
    assert [r[0] for r in rows] == [R.PRIMARY_NAME[f] for f, _ in PRIMARY]
    assert ("RQ2 sparse", 4.37, (3.36, 5.4), "recommended") in rows


def test_fig_rq1(res):
    data = R.fig_rq1(res)
    assert list(data) == ["bm25-raw", "bge-m3"]
    for retriever, points in data.items():
        assert [c for c, _ in points] == ["ragturk", *R.RQ1_CANDIDATES]
        for c, v in points:
            assert v == res["summaries"][("rq1", c, retriever)]["ALL"]["answer_in_context"]


def test_fig_pipelines(res):
    from trrag.m5 import C1, C2, C3

    rq5 = [("rq5", "e5", "intfloat/multilingual-e5-large"),
           ("rq5", "e5 → bge-reranker-v2-m3", "intfloat/multilingual-e5-large+rerank:BAAI/bge-reranker-v2-m3")]
    rq4 = [("C0", C0), ("C1", C1), ("C1-ctx", RERANK_CTX), ("C2", C2), ("C3", C3)]
    want = [(label, res["summaries"][(rq, "struct-256", name)]["ALL"]["hit"]) for rq, label, name in rq5]
    want += [(f"{c}: {R.short(n)}", res["summaries"][("rq4-pipeline", "struct-256", n)]["ALL"]["hit"])
             for c, n in rq4]
    assert R.fig_pipelines(res) == want
    assert dict(R.fig_pipelines(res))["C0: " + R.short(C0)] == 87.54


def test_fig_primary_labels_carry_the_metric(res):
    assert R.fig_primary_labels(res)[0] == "RQ1 chunking (BM25), answer@512"
    assert R.fig_primary_labels(res)[2] == "RQ2 sparse, hit@512"


def test_fig_phase2(res):
    assert R.fig_phase2(res) == [("B0", 66.0, 35.2), ("P1", 74.4, 35.6), ("P2", 75.2, 37.2), ("P3", 76.4, 38.0)]


# ---------------------------------------------------------------- values the report text cites (PLAN-M6 T4)


def test_phase2_paired_values(res):
    assert R.resolve(res, ("phase2_paired", "p1-p3-vs-b0", "P3", "B0", "diff")) == "+6.60"
    assert R.resolve(res, ("phase2_paired", "p1-p3-vs-b0", "P1", "B0", "p_holm")) == "0.0672"
    assert R.resolve(res, ("phase2_paired", "p3-vs-p2", "P3", "P2", "label")) == "not significant"


def test_context_hours_and_label_totals(res):
    ctx = json.loads((ROOT / "results" / "m5" / "contexts.json").read_text(encoding="utf-8"))
    assert R.resolve(res, ("meta", "ctx_hours")) == f"{ctx['generation']['seconds'] / 3600:.1f}" == "3.7"
    assert R.resolve(res, ("meta", "n_contexts")) == f"{ctx['n']:,}"
    assert R.resolve(res, ("meta", "labels_human_pct")) == "63.0"
    assert R.resolve(res, ("meta", "labels_judge_pct")) == "58.0"


def test_every_scalar_names_a_real_row(res):
    for key, spec in R.SCALARS.items():
        assert R.resolve(res, spec), key


def test_primary_counts(res):
    assert R.resolve(res, ("meta", "n_primary")) == "seven"
    assert R.resolve(res, ("meta", "n_primary_recommended")) == "three"


@pytest.mark.parametrize("key, value", [
    ("rq4.late_bge", "-45.15"), ("rq4.c2", "+0.45"), ("rq4.c3", "+0.49"), ("random_doc.hit", "53.89"),
    ("rq4.late_e5", "+2.85"), ("rq4.late_e5.answer", "-12.08"), ("rq3.hybrid", "-2.98"), ("rq1.bge.f512", "-15.14"),
    ("rq4.late_bge.naive", "-40.13"), ("rq4.naive_bge", "-5.02"), ("rq4.ctx_hybrid.label", "recommended"),
    ("rq5.bge.hit", "87.39"),
])
def test_sensitive_scalars_point_at_the_intended_rows(res, key, value):
    assert R.resolve(res, R.SCALARS[key]) == value

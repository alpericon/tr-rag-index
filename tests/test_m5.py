"""M5 pre-registered comparisons and the decision rule (PLAN-M5 "Sabit kararlar")."""
import pytest

from trrag.m5 import FAMILIES, PRIMARY, decision_label, family_rows


def test_families_match_the_plan():
    sizes = {name: len(f["pairs"]) for name, f in FAMILIES.items()}
    assert sizes == {"rq1-bm25-raw": 7, "rq1-bge-m3": 7, "rq2": 5, "rq3": 4, "rq3-hybrid": 1, "rq5": 6,
                     "rq4-components": 8, "rq4-pipeline": 4}
    assert FAMILIES["rq1-bm25-raw"]["metrics"] == ["answer_in_context"]
    assert FAMILIES["rq2"]["metrics"] == ["hit"]
    assert FAMILIES["rq4-pipeline"]["metrics"] == ["hit", "answer_in_context"]
    for f in FAMILIES.values():  # every pair is (rq, chunking, name) on both sides
        for a, b in f["pairs"]:
            assert len(a) == 3 and len(b) == 3


def test_primary_claims_are_pairs_of_their_families():
    for fam, pair in PRIMARY:
        assert pair in FAMILIES[fam]["pairs"]
    assert len(PRIMARY) == 7  # RQ1 x2, RQ2, RQ3, RQ5, RQ4 C1->C0, RQ4 ctx-bm25


@pytest.mark.parametrize("diff, p, expected", [
    (2.0, 0.049, "önerilir"), (1.99, 0.001, "anlamlı, eşiğin altında"), (5.0, 0.05, "anlamlı değil"),
    (-2.0, 0.01, "zarar veriyor"), (-1.0, 0.01, "anlamlı, eşiğin altında"), (0.0, 1.0, "anlamlı değil"),
])
def test_decision_rule(diff, p, expected):
    assert decision_label(diff, p) == expected


def recs(values, metric="hit"):
    return [{"qid": f"d{i}#0", metric: v} for i, v in enumerate(values)]


def test_family_rows_holm_and_points():
    records = {
        ("rq2", "c", "a"): recs([1] * 30 + [0] * 70),
        ("rq2", "c", "b"): recs([1] * 10 + [0] * 90),
        ("rq2", "c", "ref"): recs([0] * 100),
    }
    fam = {"metrics": ["hit"], "pairs": [(("rq2", "c", "a"), ("rq2", "c", "ref")), (("rq2", "c", "b"), ("rq2", "c", "ref"))]}
    rows = family_rows(records, fam, "hit", n_boot=200)
    assert [r["diff"] for r in rows] == [30.0, 10.0]
    assert rows[0]["wins"] == 30 and rows[0]["losses"] == 0
    assert rows[0]["p_holm"] >= rows[0]["p"]
    assert rows[0]["ci"][0] <= 30.0 <= rows[0]["ci"][1]
    assert rows[0]["label"] == "önerilir"


def test_family_rows_skip_ineligible_questions_for_answer_metric():
    a = recs([1, 1, None, 0], "answer_in_context")
    b = recs([0, 1, None, 0], "answer_in_context")
    fam = {"metrics": ["answer_in_context"], "pairs": [(("x", "c", "a"), ("x", "c", "b"))]}
    rows = family_rows({("x", "c", "a"): a, ("x", "c", "b"): b}, fam, "answer_in_context", n_boot=100)
    assert rows[0]["n"] == 3 and rows[0]["diff"] == pytest.approx(100 / 3, abs=0.01)


def test_bootstrap_is_seeded():
    records = {("r", "c", "a"): recs([1, 0, 1, 1, 0] * 20), ("r", "c", "b"): recs([0, 0, 1, 0, 1] * 20)}
    fam = {"metrics": ["hit"], "pairs": [(("r", "c", "a"), ("r", "c", "b"))]}
    assert family_rows(records, fam, "hit", n_boot=300) == family_rows(records, fam, "hit", n_boot=300)


def test_label_uses_the_unrounded_difference():
    # 20 wins in 1001 questions: +1.998 points, shown as 2.0 but below the +2 threshold
    records = {("rq2", "c", "a"): recs([1] * 20 + [0] * 981), ("rq2", "c", "ref"): recs([0] * 1001)}
    fam = {"metrics": ["hit"], "pairs": [(("rq2", "c", "a"), ("rq2", "c", "ref"))]}
    row = family_rows(records, fam, "hit", n_boot=100)[0]
    assert row["diff"] == 2.0 and row["label"] == "anlamlı, eşiğin altında"

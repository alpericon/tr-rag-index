"""Statistics, ranking metrics and the evaluation runner (PLAN-M2 T5)."""
import re

import pytest

from trrag.data.types import Question, Span
from trrag.eval.ranking import mrr, ndcg_at_k
from trrag.eval.run import assert_dev_only, evaluate, summarize
from trrag.eval.stats import holm, mcnemar_exact, paired_bootstrap_ci

# --- stats (mcnemar values carried over from sql-rl's tests) ---


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(11, 3) == pytest.approx(2 * 470 / 2**14)  # sum C(14, 0..3) = 470
    assert mcnemar_exact(5, 5) == 1.0  # capped at 1
    assert mcnemar_exact(3, 11) == mcnemar_exact(11, 3)


def test_holm_adjusts_and_keeps_order_monotone():
    # sorted: 0.01*3 = 0.03, 0.03*2 = 0.06, 0.04*1 = 0.04 -> raised to 0.06 (monotone)
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])  # capped at 1


def test_paired_bootstrap_ci():
    a, b = [1, 0, 1, 1, 0] * 20, [1, 0, 1, 1, 0] * 20
    assert paired_bootstrap_ci(a, b, n_boot=200, seed=0) == (0.0, 0.0, 0.0)
    a, b = [1] * 100, [0] * 50 + [1] * 50
    diff, lo, hi = paired_bootstrap_ci(a, b, n_boot=500, seed=1)
    assert diff == pytest.approx(0.5) and lo < 0.5 < hi
    assert paired_bootstrap_ci(a, b, n_boot=500, seed=1) == (diff, lo, hi)  # deterministic


# --- ranking metrics: gain = gold chars a chunk covers / all gold chars ---

GOLD = (Span("d", 10, 20),)
A, B, C = Span("d", 10, 20), Span("d", 15, 25), Span("d", 30, 40)  # gains 1.0, 0.5, 0.0


def test_ndcg_perfect_and_reversed():
    pool = [A, B, C]
    assert ndcg_at_k([A, B, C], GOLD, pool, k=10) == pytest.approx(1.0)
    assert ndcg_at_k([C, B, A], GOLD, pool, k=10) < 1.0
    assert ndcg_at_k([C], GOLD, pool, k=10) == 0.0


def test_mrr_first_overlapping_chunk():
    assert mrr([C, B, A], GOLD) == pytest.approx(1 / 2)
    assert mrr([C], GOLD) == 0.0


# --- runner ---

TEXT = "a b c d e f g h i j"
TEXTS = {"d": TEXT}


def ws(text):
    return [m.span() for m in re.finditer(r"\S+", text)]


SPANS = [Span("d", 0, 5), Span("d", 6, 11), Span("d", 12, 19)]  # "a b c", "d e f", "g h i j"
QS = [
    Question("d#q0", "d", "?", "e", "FACTUAL", (Span("d", 6, 11),), (Span("d", 8, 9),)),
    Question("d#q1", "d", "?", "uzun", "INTERPRETATION", (Span("d", 12, 19),), ()),
]


def test_evaluate_records_every_metric_and_leaves_ineligible_answer_empty():
    recs = evaluate(QS, SPANS, {"d#q0": [1, 0, 2], "d#q1": [0, 1, 2]}, TEXTS, ws, budget=3)
    r0, r1 = recs
    assert (r0["qid"], r0["category"], r0["hit"], r0["answer_in_context"], r0["mrr"]) == ("d#q0", "FACTUAL", True, True, 1.0)
    assert r1["hit"] is False and r1["answer_in_context"] is None and r1["mrr"] == pytest.approx(1 / 3)
    assert r0["tokens_used"] == 3


def test_summarize_by_category_and_answer_over_eligible_only():
    recs = evaluate(QS, SPANS, {"d#q0": [1, 0, 2], "d#q1": [0, 1, 2]}, TEXTS, ws, budget=3)
    s = summarize(recs)
    assert s["ALL"]["hit"] == pytest.approx(50.0)
    assert s["FACTUAL"]["hit"] == 100.0 and s["INTERPRETATION"]["hit"] == 0.0
    assert s["ALL"]["answer_in_context"] == 100.0 and s["ALL"]["n_answer"] == 1


def test_assert_dev_only_rejects_test_questions():
    split = {"dev": ["d"], "test": ["e"]}
    assert_dev_only(["d#q0", "d#q1"], split)
    with pytest.raises(ValueError, match="e#q0"):
        assert_dev_only(["d#q0", "e#q0"], split)
    with pytest.raises(ValueError, match="zz#q0"):  # review LOW: unknown docs are not dev either
        assert_dev_only(["zz#q0"], split)


def test_evaluate_records_secondary_budgets():
    # Primary budget 512 (design §4 after the M2 smoke test); 1024/2048 are recorded as secondary metrics.
    recs = evaluate(QS, SPANS, {"d#q0": [1, 0, 2], "d#q1": [0, 1, 2]}, TEXTS, ws, budget=3, secondary=(9,))
    r0, r1 = recs
    assert r1["hit"] is False and r1["hit@9"] is True  # 3+3+3 tokens reach "g h i" = 5 of 7 gold chars
    assert r0["answer@9"] is True and r1["answer@9"] is None
    s = summarize(recs)
    assert s["ALL"]["hit@9"] == 100.0 and s["ALL"]["answer@9"] == 100.0


def test_default_budget_is_512():
    from trrag.eval.run import BUDGET, SECONDARY_BUDGETS

    assert BUDGET == 512 and SECONDARY_BUDGETS == (1024, 2048)


def test_result_file_names_keep_dots_in_model_ids():
    # M2 review LOW: with_suffix cut "Qwen3-Embedding-0.6B" at ".6B" (fixed in 4989cb1).
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    from run_m2 import result_paths

    jsonl, summary = result_paths(Path("out"), "struct-256", "Qwen/Qwen3-Embedding-0.6B")
    assert jsonl.name == "struct-256__Qwen__Qwen3-Embedding-0.6B.jsonl"
    assert summary.name == "struct-256__Qwen__Qwen3-Embedding-0.6B.summary.json"

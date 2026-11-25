"""Budgeted coverage metric (PLAN-M0 T5), with a whitespace tokenizer.

TEXT = "a b c d e f g h i j": token k (letter) sits at char 2k, so Span(D, 0, 5) = "a b c" = 3 tokens.
"""
import re

import pytest

from trrag.data.types import Span
from trrag.eval.coverage import coverage_at_budget

D, X = "d", "x"
TEXT = "a b c d e f g h i j"
TEXTS = {D: TEXT, X: TEXT}


def ws_offsets(text):
    return [m.span() for m in re.finditer(r"\S+", text)]


def cov(ranked, gold, budget, threshold=0.5):
    return coverage_at_budget(ranked, gold, budget, TEXTS, ws_offsets, threshold=threshold)


def test_budget_filled_exactly():
    r = cov([Span(D, 0, 5), Span(D, 6, 11)], [Span(D, 0, 11)], budget=6)
    assert r.tokens_used == 6
    assert r.span_recall == pytest.approx(10 / 11)  # the space at char 5 is never retrieved


def test_span_crossing_budget_is_truncated_at_token_boundary():
    r = cov([Span(D, 0, 9)], [Span(D, 0, 5)], budget=3)  # "a b c d e" cut to "a b c"
    assert r.tokens_used == 3
    assert r.hit_all and r.span_recall == 1.0
    r = cov([Span(D, 0, 9)], [Span(D, 6, 9)], budget=3)  # "d e" falls outside the cut
    assert not r.hit_any and r.span_recall == 0.0


def test_overlapping_chunks_cost_tokens_twice_but_cover_once():
    r = cov([Span(D, 0, 5), Span(D, 2, 7)], [Span(D, 0, 7)], budget=10)
    assert r.tokens_used == 6
    assert r.span_recall == 1.0


def test_span_from_other_document_does_not_count():
    r = cov([Span(X, 0, 5)], [Span(D, 0, 5)], budget=10)
    assert r.tokens_used == 3
    assert not r.hit_any and r.span_recall == 0.0


def test_two_gold_regions_any_vs_all():
    r = cov([Span(D, 0, 5)], [Span(D, 0, 5), Span(D, 12, 17)], budget=10)
    assert r.hit_any and not r.hit_all
    assert r.span_recall == pytest.approx(0.5)


def test_hit_treats_all_gold_spans_as_one_group():
    # Primary metric (design §4, option A): >= threshold of all gold characters, regions pooled.
    gold = [Span(D, 0, 5), Span(D, 12, 17)]
    assert cov([Span(D, 0, 5)], gold, budget=10).hit  # 5 of 10 gold chars
    assert not cov([Span(D, 0, 3)], gold, budget=10).hit  # 3 of 10
    r = cov([Span(D, 0, 5)], gold, budget=10)
    assert r.hit and not r.hit_all  # pooled 50%, but the second region is not covered at all
    # Pooled recall is a weighted mean of per-region fractions, so hit implies hit_any.
    r = cov([Span(D, 0, 5)], [Span(D, 0, 9), Span(D, 12, 13)], budget=10)  # 5 of 9 + 0 of 1 = 5 of 10
    assert r.hit and r.hit_any and not r.hit_all


def test_threshold_is_inclusive():
    assert cov([Span(D, 0, 5)], [Span(D, 0, 10)], budget=10).hit_all  # exactly 0.5
    assert not cov([Span(D, 0, 3)], [Span(D, 0, 10)], budget=10).hit_all  # 0.3


def test_spans_after_budget_are_ignored():
    r = cov([Span(D, 0, 5), Span(D, 12, 17)], [Span(D, 12, 17)], budget=3)
    assert r.tokens_used == 3
    assert not r.hit_any


def test_empty_ranking():
    r = cov([], [Span(D, 0, 5)], budget=10)
    assert (r.hit, r.hit_all, r.hit_any, r.span_recall, r.tokens_used) == (False, False, False, 0.0, 0)


def test_empty_gold_raises():
    with pytest.raises(ValueError):
        cov([Span(D, 0, 5)], [], budget=10)


# --- RQ1 second metric: the answer text inside the budgeted context (design §4, option A after review) ---
from trrag.eval.coverage import answer_in_context  # noqa: E402


def ans(ranked, answers, budget):
    return answer_in_context(ranked, answers, budget, TEXTS, ws_offsets)


def test_answer_inside_context():
    assert ans([Span(D, 0, 5)], [Span(D, 2, 3)], budget=10)  # "b" inside "a b c"


def test_answer_cut_off_by_budget():
    assert not ans([Span(D, 0, 9)], [Span(D, 2, 3)], budget=1)  # context cut to "a"


def test_answer_must_be_fully_contained():
    assert not ans([Span(D, 0, 3)], [Span(D, 0, 5)], budget=10)  # "a b" holds only part of "a b c"


def test_answer_may_span_two_retrieved_chunks():
    assert ans([Span(D, 0, 3), Span(D, 2, 5)], [Span(D, 0, 5)], budget=10)


def test_any_answer_occurrence_counts():
    assert ans([Span(D, 0, 5)], [Span(D, 12, 13), Span(D, 2, 3)], budget=10)


def test_answer_in_other_document_does_not_count():
    assert not ans([Span(X, 0, 5)], [Span(D, 2, 3)], budget=10)


def test_question_without_answer_spans_is_not_eligible():
    with pytest.raises(ValueError):
        ans([Span(D, 0, 5)], [], budget=10)

"""Experiment helpers for the M2 runs (PLAN-M2 T6): chunking registry, random baselines, RQ1 selection rule,
paired comparison."""
import re

import pytest

from trrag.data.types import Chunk, Question, Span
from trrag.experiment import (
    CHUNKINGS,
    build_chunking,
    paired_compare,
    pick_rq1,
    random_corpus,
    random_within_doc,
)


def ws(text):
    return [m.span() for m in re.finditer(r"\S+", text)]


TEXT = "Bir iki üç. == Baş == Dört beş altı yedi."


def test_registry_matches_the_plan():
    assert set(CHUNKINGS) == {
        "ragturk", "fixed-128", "fixed-256", "fixed-512", "fixed-1024", "fixed-256-o64", "struct-256", "struct-512",
    }


def test_build_chunking_dispatches():
    rag = [Chunk("d", "c0", 0, 11)]
    assert build_chunking("ragturk", "d", TEXT, ws(TEXT), rag) == [Span("d", 0, 11)]
    fixed = build_chunking("fixed-128", "d", TEXT, ws(TEXT), rag)
    assert fixed == [Span("d", 0, len(TEXT))]
    assert build_chunking("struct-256", "d", TEXT, ws(TEXT), rag) == [Span("d", 0, 11), Span("d", 12, len(TEXT))]
    with pytest.raises(KeyError):
        build_chunking("fixed-99", "d", TEXT, ws(TEXT), rag)


SPANS = [Span("a", 0, 1), Span("a", 1, 2), Span("a", 2, 3), Span("b", 0, 1), Span("b", 1, 2)]
QS = [Question("a#q0", "a", "?", "x", "FACTUAL", (Span("a", 0, 1),)),
      Question("b#q0", "b", "?", "x", "FACTUAL", (Span("b", 0, 1),))]


def test_random_within_doc_ranks_only_the_gold_document_chunks():
    r = random_within_doc(SPANS, QS, seed=0)
    assert sorted(r["a#q0"]) == [0, 1, 2] and sorted(r["b#q0"]) == [3, 4]
    assert r == random_within_doc(SPANS, QS, seed=0)


def test_random_corpus_draws_k_distinct_chunks():
    r = random_corpus(SPANS, QS, seed=0, k=4)
    assert all(len(v) == 4 and len(set(v)) == 4 for v in r.values())
    assert r == random_corpus(SPANS, QS, seed=0, k=4)


def test_pick_rq1_uses_mean_answer_over_retrievers_then_hit():
    s = {
        ("fixed-256", "bm25-raw"): {"ALL": {"answer_in_context": 80.0, "hit": 50.0}},
        ("fixed-256", "bge-m3"): {"ALL": {"answer_in_context": 90.0, "hit": 60.0}},
        ("fixed-512", "bm25-raw"): {"ALL": {"answer_in_context": 84.0, "hit": 70.0}},
        ("fixed-512", "bge-m3"): {"ALL": {"answer_in_context": 86.0, "hit": 72.0}},
        ("ragturk", "bm25-raw"): {"ALL": {"answer_in_context": 70.0, "hit": 90.0}},
        ("ragturk", "bge-m3"): {"ALL": {"answer_in_context": 70.0, "hit": 90.0}},
    }
    # fixed-256 and fixed-512 tie on mean answer (85.0); fixed-512 has the higher mean hit
    assert pick_rq1(s, retrievers=["bm25-raw", "bge-m3"]) == "fixed-512"


def test_paired_compare_counts_discordant_pairs_on_shared_questions():
    a = [{"qid": "q1", "m": True}, {"qid": "q2", "m": True}, {"qid": "q3", "m": False}, {"qid": "q4", "m": None}]
    b = [{"qid": "q1", "m": False}, {"qid": "q2", "m": True}, {"qid": "q3", "m": False}, {"qid": "q4", "m": True}]
    out = paired_compare(a, b, "m")
    assert (out["n"], out["wins"], out["losses"]) == (3, 1, 0)  # q4 skipped: not eligible in a
    assert out["p"] == 1.0
    with pytest.raises(ValueError):
        paired_compare(a, b[:2], "m")


def test_lexical_overlap_is_jaccard_on_turkish_words():
    from trrag.experiment import lexical_overlap

    assert lexical_overlap("İstanbul'da ne var?", "istanbul da var") == pytest.approx(3 / 4)  # {istanbul,da,var} / {+ne}
    assert lexical_overlap("Elma", "armut") == 0.0
    assert lexical_overlap("", "armut") == 0.0


def test_pick_best_by_metric_ties_to_first_listed():
    from trrag.experiment import pick_best

    s = {"a": {"ALL": {"hit": 50.0}}, "b": {"ALL": {"hit": 60.0}}, "c": {"ALL": {"hit": 60.0}}}
    assert pick_best(s, ["a", "b", "c"], "hit") == "b"


def test_hybrid_name_parsing():
    from trrag.experiment import parse_hybrid

    assert parse_hybrid("hybrid:bm25-stem+bge-m3") == ["bm25-stem", "bge-m3"]
    assert parse_hybrid("bm25-raw") is None


def test_random_baselines_do_not_depend_on_question_order():
    # M2 review MEDIUM: glob order differs between Windows and WSL; baselines must not depend on it.
    rev = list(reversed(QS))
    assert random_within_doc(SPANS, QS, seed=3) == random_within_doc(SPANS, rev, seed=3)
    assert random_corpus(SPANS, QS, seed=3, k=4) == random_corpus(SPANS, rev, seed=3, k=4)


def test_load_ragturk_orders_by_id_not_by_filesystem():
    from pathlib import Path

    from trrag.data.corpus import load_ragturk

    fix = Path(__file__).parent / "fixtures" / "ragturk_mini"
    import shutil, tempfile

    with tempfile.TemporaryDirectory() as d:
        shutil.copy(fix / "ankara.json", Path(d) / "B.json")
        data = __import__("json").loads((fix / "ankara.json").read_text(encoding="utf-8"))
        data["article"]["id"] = "aaa_0001"
        (Path(d) / "a.json").write_text(__import__("json").dumps(data, ensure_ascii=False), encoding="utf-8")
        docs, _, qs = load_ragturk(Path(d))
    assert list(docs) == ["aaa_0001", "ankara_0001"]
    assert [q.qid for q in qs] == sorted(q.qid for q in qs)

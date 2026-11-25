"""RAGTurk loader: offset normalization and gold-span merging (PLAN-M0 T2).

Fixture text (tests/fixtures/ragturk_mini/ankara.json), chunk offsets as stored in the file:
  c0000 (0, 31)    exact
  c0001 (19, 62)   exact, overlaps c0000
  c0002 (62, 106)  stored offsets include a leading "\\n\\n"; content is stripped -> narrowed to (64, 106)
  c0003 (106, 127) exact, starts where c0002 ends (adjacent)
"""
from pathlib import Path

import pytest

from trrag.data.ragturk import load_article
from trrag.data.types import Chunk, Span

FIX = Path(__file__).parent / "fixtures" / "ragturk_mini"
DOC = "ankara_0001"


@pytest.fixture(scope="module")
def ankara():
    return load_article(FIX / "ankara.json")


def test_document_fields(ankara):
    doc, _, _ = ankara
    assert doc.doc_id == DOC
    assert doc.title == "Ankara"
    assert doc.text.startswith("Ankara Türkiye'nin başkentidir.")
    assert len(doc.text) == 127


def test_exact_offsets_kept(ankara):
    _, chunks, _ = ankara
    by_id = {c.chunk_id: c for c in chunks}
    assert by_id["c0000"] == Chunk(DOC, "c0000", 0, 31)
    assert by_id["c0001"] == Chunk(DOC, "c0001", 19, 62)
    assert by_id["c0003"] == Chunk(DOC, "c0003", 106, 127)


def test_whitespace_offsets_narrowed(ankara):
    doc, chunks, _ = ankara
    c2 = {c.chunk_id: c for c in chunks}["c0002"]
    assert (c2.start, c2.end) == (64, 106)
    assert doc.text[c2.start:c2.end] == "Şehir İç Anadolu'dadır. İklimi karasaldır."


def test_overlapping_gold_chunks_merge(ankara):
    _, _, qs = ankara
    assert qs[0].gold == (Span(DOC, 0, 62),)


def test_disjoint_gold_chunks_stay_separate_and_sorted(ankara):
    _, _, qs = ankara
    assert qs[1].gold == (Span(DOC, 0, 31), Span(DOC, 64, 106))
    assert qs[1].category == "INTERPRETATION"


def test_single_gold_chunk(ankara):
    _, _, qs = ankara
    assert qs[2].gold == (Span(DOC, 106, 127),)


def test_adjacent_gold_chunks_merge(ankara):
    _, _, qs = ankara
    assert qs[3].gold == (Span(DOC, 64, 127),)


def test_gold_merges_across_whitespace_only_gap(ankara):
    _, _, qs = ankara
    assert qs[4].gold == (Span(DOC, 19, 106),)  # c0001 (19, 62) + "\n\n" + c0002 (64, 106)


def test_gold_merges_across_heading_only_gap():
    _, _, qs = load_article(FIX / "heading.json")
    assert qs[0].gold == (Span("heading_0001", 0, 51),)  # gap " == Tarih == "


def test_gold_does_not_merge_across_content_with_equals_signs():
    _, _, qs = load_article(FIX / "heading.json")
    assert qs[1].gold == (Span("heading_0001", 51, 58), Span("heading_0001", 67, 74))  # gap " x = y = "


def test_question_ids_deterministic(ankara):
    _, _, qs = ankara
    assert [q.qid for q in qs] == [f"{DOC}#q{i}" for i in range(5)]
    assert all(q.doc_id == DOC for q in qs)
    assert load_article(FIX / "ankara.json")[2] == qs


def test_unknown_chunk_id_raises():
    with pytest.raises(ValueError, match="c0009"):
        load_article(FIX / "bad_chunk_id.json")


def test_content_mismatch_raises():
    with pytest.raises(ValueError, match="c0001"):
        load_article(FIX / "mismatch.json")

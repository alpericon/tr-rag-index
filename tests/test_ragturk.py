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


def test_gold_spans_split_by_whitespace_stay_separate(ankara):
    # Gap text is never part of gold; the metric pools a question's spans instead (design §4, option A).
    _, _, qs = ankara
    assert qs[4].gold == (Span(DOC, 19, 62), Span(DOC, 64, 106))


def test_answer_spans_are_exact_occurrences_inside_gold(ankara):
    # RQ1 second metric (design §4, option A after review): answer text located inside the gold.
    _, _, qs = ankara
    assert qs[0].answer_spans == ()  # "İklimi" occurs only outside the gold (0, 62)
    assert qs[1].answer_spans == (Span(DOC, 95, 105),)  # " karasaldır " is stripped before matching
    assert qs[2].answer_spans == (Span(DOC, 115, 120),)  # "soğuk." -> trailing "." dropped (review 2, #2)
    assert qs[3].answer_spans == tuple(Span(DOC, i, i + 1) for i in (84, 103, 108, 113))  # not 45
    assert qs[4].answer_spans == ()  # " ! " is empty after stripping punctuation


def test_question_ids_deterministic(ankara):
    _, _, qs = ankara
    assert [q.qid for q in qs] == [f"{DOC}#q{i}" for i in range(5)]
    assert all(q.doc_id == DOC for q in qs)
    assert load_article(FIX / "ankara.json")[2] == qs


def test_unknown_chunk_id_raises():
    with pytest.raises(ValueError, match="c0009"):
        load_article(FIX / "bad_chunk_id.json")


def test_whitespace_only_content_raises_instead_of_inverting():
    # Review finding 2: strip-equality holds for whitespace-only content, and narrowing would invert the span.
    from trrag.data.ragturk import _normalize

    chunk = {"id": "c9", "start_char": "3", "end_char": "11", "content": " \n"}
    with pytest.raises(ValueError, match="c9"):
        _normalize("abc   \n\n   def", chunk)


def test_content_mismatch_raises():
    with pytest.raises(ValueError, match="c0001"):
        load_article(FIX / "mismatch.json")

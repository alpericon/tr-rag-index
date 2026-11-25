"""Chunkers (PLAN-M2 T3). Unit tests use a whitespace tokenizer; one test runs the real tokenizer on data."""
import re

import pytest

from trrag.chunking import fixed_windows, struct_chunks
from trrag.data.types import Span

D = "d"


def ws(text):
    return [m.span() for m in re.finditer(r"\S+", text)]


def check_well_formed(spans, text):
    assert spans == sorted(spans)
    assert all(s.doc_id == D and 0 <= s.start < s.end <= len(text) for s in spans)
    assert all(text[s.start:s.end] == text[s.start:s.end].strip() for s in spans)  # no edge whitespace


TEXT = "a b c d e f g h i j"


def test_fixed_windows_tile_tokens_without_overlap():
    spans = fixed_windows(D, ws(TEXT), 4)
    assert [TEXT[s.start:s.end] for s in spans] == ["a b c d", "e f g h", "i j"]
    check_well_formed(spans, TEXT)


def test_fixed_windows_with_overlap_share_exactly_that_many_tokens():
    spans = fixed_windows(D, ws(TEXT), 4, overlap=2)
    assert [TEXT[s.start:s.end] for s in spans] == ["a b c d", "c d e f", "e f g h", "g h i j"]


def test_fixed_windows_edge_cases():
    assert fixed_windows(D, [], 4) == []
    assert fixed_windows(D, ws("a b"), 4) == [Span(D, 0, 3)]
    with pytest.raises(ValueError):
        fixed_windows(D, ws(TEXT), 4, overlap=4)


DOC = (
    "Giriş bir. Giriş iki uzun cümle burada. "
    "== Tarih == Tarih bir. Tarih iki. Tarih üç. "
    "= Diskografi = Albüm bir. "
    "== Ö. Ali hakkında == Son cümle."
)


def test_struct_never_splits_a_heading_and_starts_sections_with_it():
    spans = struct_chunks(D, DOC, ws(DOC), n=6)
    texts = [DOC[s.start:s.end] for s in spans]
    for heading in ("== Tarih ==", "= Diskografi =", "== Ö. Ali hakkında =="):
        holders = [t for t in texts if heading in t]
        assert len(holders) == 1 and holders[0].startswith(heading)
    check_well_formed(spans, DOC)


def test_struct_does_not_cross_section_boundaries():
    spans = struct_chunks(D, DOC, ws(DOC), n=100)  # budget large enough to pack a whole section
    assert [DOC[s.start:s.end] for s in spans] == [
        "Giriş bir. Giriş iki uzun cümle burada.",
        "== Tarih == Tarih bir. Tarih iki. Tarih üç.",
        "= Diskografi = Albüm bir.",
        "== Ö. Ali hakkında == Son cümle.",
    ]


def test_struct_packs_sentences_up_to_n_tokens():
    spans = struct_chunks(D, DOC, ws(DOC), n=6)
    assert all(len(ws(DOC[s.start:s.end])) <= 6 for s in spans)
    texts = [DOC[s.start:s.end] for s in spans]
    assert "== Tarih == Tarih bir." in texts  # the heading stays glued to its first sentence (5 tokens)
    assert "Tarih iki. Tarih üç." in texts  # the next two sentences pack into one chunk (4 tokens)


def test_struct_windows_a_sentence_longer_than_n():
    text = "Bir iki üç dört beş altı yedi sekiz dokuz on."
    spans = struct_chunks(D, text, ws(text), n=4)
    assert [text[s.start:s.end] for s in spans] == ["Bir iki üç dört", "beş altı yedi sekiz", "dokuz on."]


@pytest.mark.slow
def test_real_corpus_chunkers_cover_every_non_space_char():
    from trrag.data.corpus import RAGTURK_DIR, load_ragturk
    from trrag.eval.tokens import QWEN_TOKENIZER, qwen_token_offsets

    if not (RAGTURK_DIR.exists() and QWEN_TOKENIZER.exists()):
        pytest.skip("run scripts/download_data.py")
    docs, _, _ = load_ragturk()
    offsets = qwen_token_offsets()
    for doc in list(docs.values())[:50]:
        offs = offsets(doc.text)
        for spans in (fixed_windows(doc.doc_id, offs, 128), struct_chunks(doc.doc_id, doc.text, offs, 256)):
            covered = set()
            for s in spans:
                covered.update(range(s.start, s.end))
            missing = [i for i, ch in enumerate(doc.text) if not ch.isspace() and i not in covered]
            assert not missing, (doc.doc_id, missing[:5])


def test_struct_keeps_text_when_tokens_carry_a_leading_space():
    # Byte-level BPE: a token can start on the space before a sentence (" ==" for a heading). Regression for
    # the first real-corpus run, where the windowed sentence lost its first two characters.
    text = "Bir. == Baş == a b c d e f"
    offsets = [m.span() for m in re.finditer(r"\s?\S+", text)]
    spans = struct_chunks(D, text, offsets, n=3)
    covered = {i for s in spans for i in range(s.start, s.end)}
    assert all(i in covered for i, ch in enumerate(text) if not ch.isspace())
    assert text[spans[1].start:spans[1].end].startswith("== Baş")


def test_struct_counts_the_whitespace_tokens_between_sentences():
    # Review (M2 T1–T5) MEDIUM 1: Qwen emits whitespace tokens between sentences; packing must count the packed
    # range, not the sum of sentences. Here every space is a token: "A b." = 3, gap = 1, "C d." = 3.
    text = "A b. C d."
    offsets = [m.span() for m in re.finditer(r"\S+|\s", text)]
    spans = struct_chunks(D, text, offsets, n=6)
    assert [text[s.start:s.end] for s in spans] == ["A b.", "C d."]  # packed would be 7 tokens > 6


def test_long_equals_fragment_is_not_a_heading():
    # Review LOW: math like "= ∑ ... =" spanning hundreds of characters matched as a level-1 heading.
    text = "Bir. = " + "x" * 150 + " = İki. == Baş == Üç."
    from trrag.chunking import HEADING

    assert [m.group() for m in HEADING.finditer(text)] == ["== Baş =="]


@pytest.mark.slow
def test_real_corpus_struct_chunks_stay_within_n_tokens():
    from trrag.data.corpus import RAGTURK_DIR, load_ragturk
    from trrag.eval.tokens import QWEN_TOKENIZER, qwen_token_offsets

    if not (RAGTURK_DIR.exists() and QWEN_TOKENIZER.exists()):
        pytest.skip("run scripts/download_data.py")
    docs, _, _ = load_ragturk()
    offsets = qwen_token_offsets()
    for doc in list(docs.values())[:300]:
        offs = offsets(doc.text)
        for n in (256, 512):
            for s in struct_chunks(doc.doc_id, doc.text, offs, n):
                k = sum(1 for a, b in offs if b > s.start and a < s.end)
                assert k <= n, (doc.doc_id, n, k)

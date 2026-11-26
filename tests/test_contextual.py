"""Contextual retrieval helpers (PLAN-M4 T1)."""
import pytest

from trrag.contextual import (
    PROMPT_TEMPLATE,
    build_prompt,
    cache_key,
    contextual_texts,
    doc_window,
    non_turkish,
)
from trrag.data.types import Span


def char_tokens(text):
    """One token per character: easy arithmetic for window tests."""
    return [(i, i + 1) for i in range(len(text))]


def test_short_document_window_is_the_whole_document():
    text = "abcdefghij"
    assert doc_window(text, char_tokens(text), Span("d", 3, 5), max_tokens=100) == (0, 10)


def test_long_document_window_contains_the_chunk_and_respects_the_limit():
    text = "x" * 1000
    span = Span("d", 500, 540)
    start, end = doc_window(text, char_tokens(text), span, max_tokens=200)
    assert start <= 500 and 540 <= end
    assert end - start == 200
    assert abs((start + end) / 2 - 520) <= 1  # centred on the chunk


@pytest.mark.parametrize("span, expected", [(Span("d", 0, 20), (0, 100)), (Span("d", 980, 1000), (900, 1000))])
def test_window_slides_at_document_edges(span, expected):
    text = "y" * 1000
    assert doc_window(text, char_tokens(text), span, max_tokens=100) == expected


def test_window_follows_real_token_offsets():
    text = "aa bb cc dd ee ff"
    offsets = [(0, 2), (3, 5), (6, 8), (9, 11), (12, 14), (15, 17)]
    start, end = doc_window(text, offsets, Span("d", 6, 8), max_tokens=3)
    assert text[start:end] == "bb cc dd"


def test_prompt_puts_the_document_first_and_the_chunk_last():
    doc = "Ankara Türkiye'nin başkentidir. 1923'te başkent oldu."
    span = Span("d", 32, len(doc))
    prompt = build_prompt(doc, span, (0, len(doc)))
    assert prompt.startswith("<belge>\n" + doc + "\n</belge>")
    assert prompt.endswith("Yalnızca bağlamı yaz, başka bir şey yazma.")
    assert prompt.index("<parça>\n" + doc[32:] + "\n</parça>") > prompt.index("</belge>")
    # the prefix shared by every chunk of a document ends with the document
    assert build_prompt(doc, Span("d", 0, 31), (0, len(doc))).split("</belge>")[0] == prompt.split("</belge>")[0]
    assert PROMPT_TEMPLATE.count("{doc}") == 1 and PROMPT_TEMPLATE.count("{chunk}") == 1


def test_prompt_uses_only_the_window():
    doc = "baş " * 10 + "orta parça " + "son " * 10
    span = Span("d", 40, 51)
    prompt = build_prompt(doc, span, (36, 55))
    assert "<belge>\n" + doc[36:55] + "\n</belge>" in prompt


def test_contextual_text_is_context_blank_line_chunk():
    assert contextual_texts(["parça"], [" Bağlam. "]) == ["Bağlam.\n\nparça"]
    assert contextual_texts(["parça"], [""]) == ["parça"]  # an empty generation leaves the chunk as is
    with pytest.raises(ValueError):
        contextual_texts(["a", "b"], ["x", None])
    with pytest.raises(ValueError):
        contextual_texts(["a", "b"], ["x"])


def test_cache_key_changes_with_every_input():
    spans, texts = [Span("d", 0, 3)], ["abc"]
    base = dict(model="m", revision="r", template=PROMPT_TEMPLATE, settings={"max_new_tokens": 128},
                spans=spans, texts=texts)
    k = cache_key(**base)
    assert k == cache_key(**base)
    for change in ({"model": "m2"}, {"revision": "r2"}, {"template": PROMPT_TEMPLATE + " "},
                   {"settings": {"max_new_tokens": 64}}, {"spans": [Span("d", 0, 4)]}, {"texts": ["abd"]}):
        assert cache_key(**(base | change)) != k


def test_non_turkish_flags_foreign_scripts_only():
    assert not non_turkish("Bu parça, Ankara'nın 1923'te başkent oluşunu anlatır (İç Anadolu; ğüşıöç ÂÎÛ).")
    assert not non_turkish("Café Müller, São Paulo ve Ñandú")  # Latin titles in the corpus (M4 smoke)
    assert non_turkish("Bu parça 安卡拉 hakkında.")
    assert non_turkish("Это Анкара")


@pytest.mark.parametrize("full, sub, expected", [
    (1.0, 0.5, "full"), (4.0, 1.0, "full"), (4.01, 1.0, "sub"), (20.0, 12.0, "sub"), (30.0, 12.01, "stop"),
])
def test_cost_gate_rule_boundaries(full, sub, expected):
    from trrag.contextual import decide_corpus

    assert decide_corpus(full, sub) == expected  # PLAN-M4: <= 4 h full; <= 12 h sub; otherwise stop

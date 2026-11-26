"""Late chunking helpers (PLAN-M4 T2), with fake tokenizers and hidden states."""
import numpy as np
import pytest

from trrag.data.types import Span
from trrag.retrieval.late import late_chunk_doc, pack_windows, pool_spans


def test_packing_keeps_order_and_never_splits_a_chunk():
    sizes = [3, 4, 2, 5, 1]
    windows, oversize = pack_windows(len(sizes), lambda i, j: sum(sizes[i:j]), max_tokens=7)
    assert windows == [(0, 2), (2, 4), (4, 5)]
    assert oversize == []
    assert [k for i, j in windows for k in range(i, j)] == list(range(len(sizes)))


def test_oversize_chunk_gets_its_own_window_and_is_counted():
    sizes = [2, 9, 2]
    windows, oversize = pack_windows(len(sizes), lambda i, j: sum(sizes[i:j]), max_tokens=5)
    assert windows == [(0, 1), (1, 2), (2, 3)]
    assert oversize == [1]


def test_packing_counts_the_whole_range_not_the_sum():
    # the range i..j may cost more than the sum of its chunks (gaps between chunks are tokens too)
    sizes = [2, 2, 2]
    windows, _ = pack_windows(3, lambda i, j: sum(sizes[i:j]) + (j - i - 1), max_tokens=6)
    assert windows == [(0, 2), (2, 3)]


def test_tokens_go_to_the_span_they_overlap():
    hidden = np.array([[1.0, 0], [0, 1.0], [1.0, 1.0], [3.0, 0]])
    offsets = [(0, 2), (2, 4), (3, 6), (6, 8)]  # token 2 straddles the boundary at 5
    out = pool_spans(hidden, offsets, [(0, 5), (5, 8)])
    np.testing.assert_allclose(out[0], np.array([2.0, 2.0]) / np.linalg.norm([2.0, 2.0]))
    np.testing.assert_allclose(out[1], np.array([4.0, 1.0]) / np.linalg.norm([4.0, 1.0]))


def test_empty_offsets_special_tokens_are_ignored_and_vectors_are_unit_length():
    hidden = np.array([[100.0, 100.0], [1.0, 0], [0, 2.0], [100.0, -5.0]])
    offsets = [(0, 0), (0, 3), (3, 5), (0, 0)]  # <s> ... </s>
    out = pool_spans(hidden, offsets, [(0, 5)])
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0)
    np.testing.assert_allclose(out[0], np.array([0.5, 1.0]) / np.linalg.norm([0.5, 1.0]))


def test_span_without_tokens_is_an_error():
    with pytest.raises(ValueError):
        pool_spans(np.ones((2, 2)), [(0, 2), (2, 4)], [(10, 12)])


class CharModel:
    """One token per character plus <s>/</s>; the hidden state of a character is its code point, one-hot-ish."""

    def tokenize(self, text):
        return [(0, 0)] + [(i, i + 1) for i in range(len(text))] + [(0, 0)]

    def embed(self, text):
        offsets = self.tokenize(text)
        hidden = np.array([[0.0, 0.0] if s == e else [float(ord(text[s]) == ord("a")), 1.0] for s, e in offsets])
        self.seen.append(text)
        return offsets, hidden

    def __init__(self):
        self.seen = []


def test_late_chunk_doc_windows_prefix_and_alignment():
    doc = "aaxx bbbb aaaa"
    spans = [Span("d", 0, 4), Span("d", 5, 9), Span("d", 10, 14)]
    m = CharModel()
    out, oversize = late_chunk_doc(doc, spans, m.tokenize, m.embed, max_tokens=2 + 3 + 9, prefix="p: ", late=True)
    # windows: "p: aaxx bbbb" (3+9+2 tokens) and "p: aaaa"
    assert m.seen == ["p: aaxx bbbb", "p: aaaa"]
    assert oversize == []
    exp = [np.array([0.5, 1.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0])]  # prefix chars never pooled
    for got, e in zip(out, exp):
        np.testing.assert_allclose(got, e / np.linalg.norm(e))


def test_naive_mode_encodes_each_chunk_alone():
    doc = "aaxx bbbb"
    spans = [Span("d", 0, 4), Span("d", 5, 9)]
    m = CharModel()
    late_chunk_doc(doc, spans, m.tokenize, m.embed, max_tokens=100, prefix="", late=False)
    assert m.seen == ["aaxx", "bbbb"]

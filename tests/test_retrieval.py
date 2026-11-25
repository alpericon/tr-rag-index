"""Retrievers (PLAN-M2 T4): BM25 with Turkish analyzers, dense with a cache, reciprocal rank fusion."""
import numpy as np
import pytest

from trrag.data.types import Span
from trrag.retrieval.bm25 import BM25Index
from trrag.retrieval.dense import DenseIndex, cache_key
from trrag.retrieval.fusion import rrf
from trrag.text import make_analyzer

CORPUS = ["Ankara Türkiye'nin başkentidir.", "İstanbul Boğazı iki kıtayı ayırır.", "İzmir Ege'dedir, Ankara'ya uzaktır."]


def test_bm25_ranks_the_matching_document_first():
    idx = BM25Index(CORPUS, make_analyzer("raw"))
    ids, scores = idx.search(["Türkiye'nin başkenti Ankara"], k=3)
    assert ids[0][0] == 0
    assert scores[0][0] > scores[0][1]


def test_bm25_stem_analyzer_matches_inflected_forms_raw_does_not():
    corpus = ["Kitaplarımızdan bahsetti.", "Elma ve armut."]
    raw_ids, raw_scores = BM25Index(corpus, make_analyzer("raw")).search(["kitap"], k=2)
    stem_ids, stem_scores = BM25Index(corpus, make_analyzer("stem")).search(["kitap"], k=2)
    assert raw_scores[0].max() == 0.0
    assert stem_ids[0][0] == 0 and stem_scores[0][0] > 0


def test_bm25_k_larger_than_corpus_is_clamped():
    ids, _ = BM25Index(CORPUS, make_analyzer("raw")).search(["ankara"], k=50)
    assert len(ids[0]) == 3


class FakeEncoder:
    """Bag-of-letters encoder; counts calls so the cache can be tested."""

    model_id = "fake/letters"
    max_tokens = 512

    def __init__(self):
        self.calls = []

    def encode(self, texts, kind):
        self.calls.append((kind, len(texts)))
        out = np.zeros((len(texts), 32), dtype=np.float32)
        for i, t in enumerate(texts):
            for ch in t.lower():
                out[i, ord(ch) % 32] += 1
        return out / np.linalg.norm(out, axis=1, keepdims=True)


SPANS = [Span("d", 0, 10), Span("d", 10, 20), Span("e", 0, 5)]
TEXTS = ["aaaa aaaa", "bbbb bbbb", "cccc"]


def test_dense_ranks_by_cosine(tmp_path):
    idx = DenseIndex(FakeEncoder(), SPANS, TEXTS, cache_dir=tmp_path)
    ids, scores = idx.search(["bbbb bbbb"], k=3)  # identical text -> cosine 1
    assert ids[0][0] == 1
    assert scores[0][0] == pytest.approx(1.0, abs=1e-3)


def test_dense_cache_is_reused_and_keyed_by_spans(tmp_path):
    enc = FakeEncoder()
    DenseIndex(enc, SPANS, TEXTS, cache_dir=tmp_path)
    DenseIndex(enc, SPANS, TEXTS, cache_dir=tmp_path)
    assert [c for c in enc.calls if c[0] == "doc"] == [("doc", 3)]  # encoded once
    assert cache_key(enc, SPANS, TEXTS) != cache_key(enc, SPANS[:2], TEXTS[:2])
    assert cache_key(enc, SPANS, TEXTS) != cache_key(enc, [Span("d", 0, 11), *SPANS[1:]], TEXTS)


def test_rrf_matches_hand_computation():
    # scores: 0 -> 1/61 + 1/62, 1 -> 1/62 + 1/63, 2 -> 1/63 + 1/61
    assert rrf([[0, 1, 2], [2, 0, 1]], k=60) == [0, 2, 1]


def test_rrf_handles_items_missing_from_one_ranking():
    assert rrf([[0, 1], [2]], k=60) == [0, 2, 1]  # 0 and 2 tie at 1/61; tie broken by first appearance


def test_cache_key_covers_texts_and_encoder_settings():
    # Review (M2 T1–T5) MEDIUM 2: same spans with other texts (M4 contextual retrieval) or another revision /
    # prefix must not reuse stale embeddings.
    enc = FakeEncoder()
    assert cache_key(enc, SPANS, TEXTS) != cache_key(enc, SPANS, ["x", *TEXTS[1:]])
    other = FakeEncoder()
    other.signature = {"revision": "abc", "doc_prefix": "passage: "}
    assert cache_key(enc, SPANS, TEXTS) != cache_key(other, SPANS, TEXTS)


def test_first_run_and_cached_run_search_identical_fp16_embeddings(tmp_path):
    first = DenseIndex(FakeEncoder(), SPANS, TEXTS, cache_dir=tmp_path)
    second = DenseIndex(FakeEncoder(), SPANS, TEXTS, cache_dir=tmp_path)
    assert np.array_equal(first.emb, second.emb)
    assert not list(tmp_path.rglob("*.tmp*"))  # written atomically, no temp file left behind


def test_model_registry_matches_model_cards():
    from trrag.retrieval.dense import MODELS

    assert MODELS["newmindai/Mursit-Large-TR-Retrieval"]["max_tokens"] == 2048  # ModernBERT, 2048 positions
    assert MODELS["trmteb/turkish-embedding-model"]["max_tokens"] == 512
    assert MODELS["intfloat/multilingual-e5-large"]["max_tokens"] == 512
    assert all(len(m["revision"]) == 40 for m in MODELS.values())  # every model pinned to a full commit

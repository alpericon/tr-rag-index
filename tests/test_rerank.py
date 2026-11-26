"""Reranking (PLAN-M3 T1), with a fake scorer."""
import pytest

from trrag.retrieval.rerank import RERANKERS, rerank

TEXTS = ["alfa", "beta", "gama", "delta", "epsilon"]


class FakeScorer:
    """Scores a pair by the given table (query, text) -> score; records every call."""

    def __init__(self, table):
        self.table = table
        self.calls = []

    def score(self, pairs):
        self.calls.append(list(pairs))
        return [self.table.get(p, 0.0) for p in pairs]


def test_top_n_reordered_tail_kept():
    scorer = FakeScorer({("q", "gama"): 3.0, ("q", "alfa"): 1.0, ("q", "beta"): 2.0})
    out = rerank({"q1": [0, 1, 2, 3, 4]}, {"q1": "q"}, TEXTS, scorer, top_n=3)
    assert out["q1"] == [2, 1, 0, 3, 4]


def test_ties_keep_the_original_order():
    out = rerank({"q1": [4, 3, 2]}, {"q1": "q"}, TEXTS, FakeScorer({}), top_n=3)
    assert out["q1"] == [4, 3, 2]


def test_top_n_longer_than_ranking():
    scorer = FakeScorer({("q", "beta"): 1.0})
    assert rerank({"q1": [0, 1]}, {"q1": "q"}, TEXTS, scorer, top_n=50)["q1"] == [1, 0]


def test_pairs_use_the_right_query_and_texts():
    scorer = FakeScorer({})
    rerank({"a": [0, 1], "b": [2]}, {"a": "qa", "b": "qb"}, TEXTS, scorer, top_n=2)
    sent = [p for call in scorer.calls for p in call]
    assert sorted(sent) == sorted([("qa", "alfa"), ("qa", "beta"), ("qb", "gama")])


def test_registry_pinned_to_full_commits():
    assert len(RERANKERS) == 5
    assert all(len(m["revision"]) == 40 for m in RERANKERS.values())
    assert RERANKERS["cross-encoder/ms-marco-MiniLM-L12-v2"]["max_tokens"] == 512


def test_scorer_returning_too_few_scores_fails_loudly():
    # M3 T4 review LOW: zip() silently dropped candidates.
    class Short:
        def score(self, pairs):
            return [1.0] * (len(pairs) - 1)

    with pytest.raises(ValueError):
        rerank({"q1": [0, 1, 2, 3]}, {"q1": "q"}, TEXTS, Short(), top_n=3)


def test_every_reranker_capped_at_512_tokens():
    # M3 T4 review MEDIUM: PLAN-M3 fixes reranker input at 512 tokens.
    assert {m["max_tokens"] for m in RERANKERS.values()} == {512}


def test_plain_pair_models_use_the_sequence_classification_reranker():
    # M3 T2 smoke: sentence-transformers 6.3 loads seroe/Qwen3-...-turkish-triplet in chat-message mode, which
    # cannot render (query, text) pairs; it is scored with transformers directly, as it was trained.
    from trrag.retrieval.rerank import CrossEncoderReranker, SeqClsPairReranker, reranker_class

    assert reranker_class("seroe/Qwen3-Reranker-0.6B-turkish-triplet") is SeqClsPairReranker
    assert reranker_class("BAAI/bge-reranker-v2-m3") is CrossEncoderReranker
    assert reranker_class("Qwen/Qwen3-Reranker-0.6B") is CrossEncoderReranker


def test_parse_config_inverts_config_name():
    # M3 review LOW: m4_base must be reconstructable (parse_hybrid alone would treat "rerank:..." as an embedder).
    from trrag.retrieval.rerank import config_name, parse_config

    name = "hybrid:bm25-lemma+intfloat/multilingual-e5-large+rerank:BAAI/bge-reranker-v2-m3"
    assert parse_config(name) == ("hybrid:bm25-lemma+intfloat/multilingual-e5-large", "BAAI/bge-reranker-v2-m3")
    assert parse_config("intfloat/multilingual-e5-large") == ("intfloat/multilingual-e5-large", None)
    for pool, rr in [("bge-m3", None), ("bm25-lemma", "Qwen/Qwen3-Reranker-0.6B")]:
        assert parse_config(config_name(pool, rr)) == (pool, rr)


def test_seqcls_scores_come_back_in_input_order():
    # M3 review LOW: score() sorts pairs by length for batching; results must be unsorted correctly.
    torch = pytest.importorskip("torch")  # GPU env only (WSL); the Windows venv has no torch

    from trrag.retrieval.rerank import SeqClsPairReranker

    class Tok:
        def __call__(self, qs, ts, **kw):
            class Enc(dict):
                def to(self, device):
                    return self
            return Enc(lens=torch.tensor([[float(len(q) + len(t))] for q, t in zip(qs, ts)]))

    class Model:
        def __call__(self, lens):
            class Out:
                logits = lens * 10  # score = 10 * pair length
            return Out()

    rr = SeqClsPairReranker.__new__(SeqClsPairReranker)
    rr.tokenizer, rr.model, rr.batch_size, rr.device = Tok(), Model(), 2, "cpu"
    rr.cfg = {"max_tokens": 512}
    pairs = [("q", "uzun metin burada"), ("q", "a"), ("q", "orta metin"), ("qq", "bb")]
    assert rr.score(pairs) == [10.0 * (len(q) + len(t)) for q, t in pairs]

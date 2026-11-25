"""Rank metrics for comparisons at a fixed chunking (RQ2/RQ3; PLAN-M2 "Sabit kararlar").

Gain of a chunk = gold characters it covers / all gold characters of the question.
"""
import math
from collections.abc import Sequence

from trrag.data.types import Span


def gain(chunk: Span, gold: Sequence[Span]) -> float:
    total = sum(len(g) for g in gold)
    covered = sum(
        max(0, min(chunk.end, g.end) - max(chunk.start, g.start)) for g in gold if g.doc_id == chunk.doc_id
    )
    return covered / total


def ndcg_at_k(ranked: Sequence[Span], gold: Sequence[Span], pool: Sequence[Span], k: int = 10) -> float:
    """`pool`: every chunk of the same chunking that overlaps the gold (defines the ideal ranking)."""
    dcg = sum(gain(s, gold) / math.log2(i + 2) for i, s in enumerate(ranked[:k]))
    ideal = sorted((gain(s, gold) for s in pool), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def mrr(ranked: Sequence[Span], gold: Sequence[Span]) -> float:
    for i, s in enumerate(ranked, start=1):
        if gain(s, gold) > 0:
            return 1.0 / i
    return 0.0

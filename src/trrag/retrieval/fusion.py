"""Reciprocal rank fusion."""
from collections.abc import Sequence


def rrf(rankings: Sequence[Sequence[int]], k: int = 60) -> list[int]:
    """Fuse rankings by sum of 1 / (k + rank), rank starting at 1. Ties keep the order of first appearance."""
    score: dict[int, float] = {}
    first: dict[int, int] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            score[item] = score.get(item, 0.0) + 1.0 / (k + rank)
            first.setdefault(item, len(first))
    return sorted(score, key=lambda i: (-score[i], first[i]))

"""BM25 over chunk texts with a Turkish analyzer (raw / stem / lemma), via bm25s (PLAN-M2 T4)."""
from collections.abc import Callable, Sequence

import bm25s
import numpy as np


class BM25Index:
    def __init__(self, texts: Sequence[str], analyzer: Callable[[str], list[str]]):
        self.analyzer = analyzer
        self.n = len(texts)
        self._bm25 = bm25s.BM25()
        self._bm25.index([analyzer(t) for t in texts], show_progress=False)

    def search(self, queries: Sequence[str], k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (ids, scores), each of shape (len(queries), min(k, corpus size)), best first."""
        k = min(k, self.n)
        return self._bm25.retrieve([self.analyzer(q) for q in queries], k=k, show_progress=False)

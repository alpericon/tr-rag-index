"""Cross-encoder reranking of the top-N candidates (PLAN-M3 T1).

A scorer has `score(pairs) -> list[float]` for (query, text) pairs; higher means more relevant.
`CrossEncoderReranker` is the real one (sentence-transformers, imported lazily so CPU tests use a fake).
"""
from collections.abc import Mapping, Sequence

# Pinned to full commits (checked 2026-11-26). Every model is capped at 512 input tokens (PLAN-M3 "Uzunluk"):
# a query plus a struct-256 chunk (<= 256 Qwen tokens). `template_tokens` estimates what sentence-transformers adds
# around the pair for the Qwen3 rerankers (chat template + instruction, ~60–80 tokens; M3 T4 review).
RERANKERS = {
    "cross-encoder/ms-marco-MiniLM-L12-v2": {
        "revision": "7b0235231ca2674cb8ca8f022859a6eba2b1c968", "max_tokens": 512, "dtype": "float16",
    },
    "BAAI/bge-reranker-v2-m3": {
        "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e", "max_tokens": 512, "dtype": "float16",
    },
    "Qwen/Qwen3-Reranker-0.6B": {
        "revision": "e61197ed45024b0ed8a2d74b80b4d909f1255473", "max_tokens": 512, "dtype": "bfloat16",
        "template_tokens": 100,
    },
    "seroe/bge-reranker-v2-m3-turkish-triplet": {
        "revision": "5dbea7efe856e2e48f1bd4b7533d3053cd58d60e", "max_tokens": 512, "dtype": "float16",
    },
    "seroe/Qwen3-Reranker-0.6B-turkish-triplet": {
        "revision": "af58458f3b6d3f255862326d51b0a1c0281c058a", "max_tokens": 512, "dtype": "bfloat16",
    },
}


def rerank(rankings: Mapping[str, Sequence[int]], queries: Mapping[str, str], texts: Sequence[str], scorer,
           top_n: int) -> dict[str, list[int]]:
    """Reorder each ranking's first top_n items by scorer score (stable on ties); keep the rest as is."""
    pairs, owners = [], []
    for qid, ranked in rankings.items():
        for pos, i in enumerate(ranked[:top_n]):
            pairs.append((queries[qid], texts[i]))
            owners.append((qid, pos))
    scores = scorer.score(pairs) if pairs else []
    by_q: dict[str, list[tuple[float, int]]] = {qid: [] for qid in rankings}
    for (qid, pos), s in zip(owners, scores, strict=True):  # a short score list must not drop candidates
        by_q[qid].append((float(s), pos))
    out = {}
    for qid, ranked in rankings.items():
        head = sorted(by_q[qid], key=lambda x: (-x[0], x[1]))
        out[qid] = [ranked[pos] for _, pos in head] + list(ranked[top_n:])
    return out


class CrossEncoderReranker:
    def __init__(self, model_id: str, batch_size: int = 32, device: str = "cuda"):
        import torch
        from sentence_transformers import CrossEncoder

        cfg = RERANKERS[model_id]
        self.model_id = model_id
        self.cfg = cfg
        self.batch_size = batch_size
        self.model = CrossEncoder(
            model_id, revision=cfg["revision"], device=device, max_length=cfg["max_tokens"],
            model_kwargs={"dtype": getattr(torch, cfg["dtype"])},
        )

    def describe(self) -> dict:
        p = next(self.model.model.parameters())
        return {"dtype": str(p.dtype), "max_length": self.model.max_length, "num_labels": self.model.num_labels}

    def n_truncated(self, pairs) -> int:
        """Pairs over the cap; for template-based models the estimated template length is added (approximate)."""
        enc = self.model.tokenizer([q for q, _ in pairs], [t for _, t in pairs], add_special_tokens=True)
        extra = self.cfg.get("template_tokens", 0)
        return sum(len(x) + extra > self.cfg["max_tokens"] for x in enc["input_ids"])

    def score(self, pairs) -> list[float]:
        return self.model.predict(list(pairs), batch_size=self.batch_size, show_progress_bar=True).tolist()

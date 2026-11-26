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
        # A Qwen3ForSequenceClassification head trained with the older CrossEncoder on plain (query, text) pairs.
        # sentence-transformers 6.3 loads it in chat-message mode, which cannot render pairs (M3 T2 smoke test), so
        # it is scored with transformers directly: tokenizer(query, text) -> logit, as in training.
        "plain_pairs": True,
    },
}


def config_name(pool: str, reranker: str | None) -> str:
    """'<pool>' or '<pool>+rerank:<reranker>' (pool may itself be 'hybrid:a+b')."""
    return pool if reranker is None else f"{pool}+rerank:{reranker}"


def parse_config(name: str) -> tuple[str, str | None]:
    """Inverse of config_name: (pool, reranker or None)."""
    pool, sep, reranker = name.partition("+rerank:")
    return (pool, reranker) if sep else (name, None)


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
        return {"dtype": str(p.dtype), "max_length": self.model.max_length, "num_labels": self.model.num_labels,
                "revision": self.cfg["revision"]}

    def n_truncated(self, pairs) -> int:
        """Pairs over the cap; for template-based models the estimated template length is added (approximate)."""
        enc = self.model.tokenizer([q for q, _ in pairs], [t for _, t in pairs], add_special_tokens=True)
        extra = self.cfg.get("template_tokens", 0)
        return sum(len(x) + extra > self.cfg["max_tokens"] for x in enc["input_ids"])

    def score(self, pairs) -> list[float]:
        return self.model.predict(list(pairs), batch_size=self.batch_size, show_progress_bar=True).tolist()


class SeqClsPairReranker:
    """transformers sequence classification on tokenizer(query, text) pairs (the pre-v5 CrossEncoder recipe)."""

    def __init__(self, model_id: str, batch_size: int = 32, device: str = "cuda"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        cfg = RERANKERS[model_id]
        self.model_id, self.cfg, self.batch_size, self.device = model_id, cfg, batch_size, device
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=cfg["revision"])
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id, revision=cfg["revision"], dtype=getattr(torch, cfg["dtype"])
        ).to(device).eval()
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.config.pad_token_id = self.tokenizer.pad_token_id  # needed to find the last token per row

    def describe(self) -> dict:
        p = next(self.model.parameters())
        return {"dtype": str(p.dtype), "max_length": self.cfg["max_tokens"], "num_labels": self.model.config.num_labels,
                "scorer": "transformers sequence classification", "revision": self.cfg["revision"]}

    def n_truncated(self, pairs) -> int:
        enc = self.tokenizer([q for q, _ in pairs], [t for _, t in pairs], add_special_tokens=True)
        return sum(len(x) > self.cfg["max_tokens"] for x in enc["input_ids"])

    def score(self, pairs) -> list[float]:
        import torch
        from tqdm import tqdm

        pairs = list(pairs)
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))  # less padding
        out = [0.0] * len(pairs)
        for b in tqdm(range(0, len(order), self.batch_size), desc="Batches"):
            idx = order[b : b + self.batch_size]
            enc = self.tokenizer([pairs[i][0] for i in idx], [pairs[i][1] for i in idx], padding=True,
                                 truncation="longest_first", max_length=self.cfg["max_tokens"], return_tensors="pt")
            with torch.no_grad():
                logits = self.model(**enc.to(self.device)).logits.float()
            for i, v in zip(idx, logits[:, 0].tolist(), strict=True):
                out[i] = v
        return out


def reranker_class(model_id: str):
    return SeqClsPairReranker if RERANKERS[model_id].get("plain_pairs") else CrossEncoderReranker


def make_reranker(model_id: str, batch_size: int = 32):
    return reranker_class(model_id)(model_id, batch_size=batch_size)

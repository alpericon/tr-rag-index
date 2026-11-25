"""Dense retrieval: encode chunks once (cached as fp16 .npy), brute-force cosine search (PLAN-M2 T4).

An encoder has `model_id`, `max_tokens`, an optional `signature` dict (anything that changes its vectors) and
`encode(texts, kind) -> L2-normalized float array`, where kind is "query" or "doc". `SentenceTransformerEncoder`
is the real one; it imports sentence-transformers lazily so the CPU-only Windows environment can run the tests
with a fake encoder.
"""
import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from trrag.data.types import Span

# Per model, from the model cards / config files at the pinned revision (checked 2026-11-26):
#   max_tokens = min(sentence-transformers max_seq_length, max_position_embeddings - 2 for XLM-R);
#   prefix = text prepended; prompt_name = the model's own sentence-transformers prompt; dtype = load dtype
#   (fp16, or bf16 where the checkpoint is bf16 / the architecture prefers it).
MODELS = {
    "BAAI/bge-m3": {
        "revision": "5617a9f61b028005a4858fdac845db406aefb181", "max_tokens": 8192, "dtype": "float16",
    },
    "intfloat/multilingual-e5-large": {
        "revision": "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3", "max_tokens": 512, "dtype": "float16",
        "query_prefix": "query: ", "doc_prefix": "passage: ",
    },
    "Qwen/Qwen3-Embedding-0.6B": {
        "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", "max_tokens": 8192, "dtype": "bfloat16",
        "query_prompt_name": "query",  # card: instruction for queries only, documents as is
    },
    "newmindai/Mursit-Large-TR-Retrieval": {  # ModernBERT, 2048 positions; card prompts are empty
        "revision": "eb97c09f1dc97d531f8a42e9e8bb966f84e12768", "max_tokens": 2048, "dtype": "bfloat16",
    },
    "trmteb/turkish-embedding-model": {  # BERT, 512 positions, no prompts
        "revision": "b4f74908c081f421891881f016056a6e3971d9f5", "max_tokens": 512, "dtype": "float16",
    },
}


def cache_key(encoder, spans: Sequence[Span], texts: Sequence[str]) -> str:
    """Everything that determines the cached vectors: model, its settings, the spans and the exact texts."""
    text_hash = hashlib.sha256("\x00".join(texts).encode("utf-8")).hexdigest()
    payload = json.dumps(
        [
            encoder.model_id,
            encoder.max_tokens,
            getattr(encoder, "signature", {}),
            [(s.doc_id, s.start, s.end) for s in spans],
            text_hash,
        ],
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class DenseIndex:
    def __init__(self, encoder, spans: Sequence[Span], texts: Sequence[str], cache_dir: Path):
        self.encoder = encoder
        key = cache_key(encoder, spans, texts)
        path = Path(cache_dir) / encoder.model_id.replace("/", "__") / f"{key[:24]}.npy"
        if path.exists():
            self.emb = np.load(path).astype(np.float32)
        else:
            emb16 = np.asarray(encoder.encode(list(texts), "doc"), dtype=np.float32).astype(np.float16)
            self.emb = emb16.astype(np.float32)  # search the same fp16 values a cached run will load
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            with tmp.open("wb") as f:
                np.save(f, emb16)
            os.replace(tmp, path)

    def search(self, queries: Sequence[str], k: int, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
        k = min(k, len(self.emb))
        q = np.asarray(self.encoder.encode(list(queries), "query"), dtype=np.float32)
        ids, scores = [], []
        for i in range(0, len(q), batch):
            s = q[i : i + batch] @ self.emb.T
            top = np.argpartition(-s, k - 1, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(s, top, axis=1), axis=1, kind="stable")
            top = np.take_along_axis(top, order, axis=1)
            ids.append(top)
            scores.append(np.take_along_axis(s, top, axis=1))
        return np.vstack(ids), np.vstack(scores)


class SentenceTransformerEncoder:
    def __init__(self, model_id: str, batch_size: int = 32, device: str = "cuda"):
        import torch
        from sentence_transformers import SentenceTransformer

        cfg = MODELS[model_id]
        self.model_id = model_id
        self.cfg = cfg
        self.batch_size = batch_size
        self.model = SentenceTransformer(
            model_id, revision=cfg["revision"], device=device, model_kwargs={"dtype": getattr(torch, cfg["dtype"])}
        )
        # Never above what the model itself allows (its own max_seq_length from sentence_bert_config).
        self.max_tokens = min(cfg["max_tokens"], self.model.max_seq_length or cfg["max_tokens"])
        self.model.max_seq_length = self.max_tokens
        self.signature = {k: v for k, v in cfg.items() if k != "max_tokens"}

    def describe(self) -> dict:
        """What was actually loaded, for the run log (review: verify dtype, prompts and lengths)."""
        p = next(self.model.parameters())
        return {
            "dtype": str(p.dtype),
            "max_seq_length": self.model.max_seq_length,
            "tokenizer_max": getattr(self.model.tokenizer, "model_max_length", None),
            "prompts": dict(getattr(self.model, "prompts", {}) or {}),
            "default_prompt_name": getattr(self.model, "default_prompt_name", None),
        }

    def n_truncated(self, texts: Sequence[str]) -> int:
        """How many documents exceed the model's max length once the doc prefix is added (they are cut)."""
        prefix = self.cfg.get("doc_prefix", "")
        ids = self.model.tokenizer([prefix + t for t in texts], add_special_tokens=True)["input_ids"]
        return sum(len(x) > self.max_tokens for x in ids)

    def encode(self, texts: Sequence[str], kind: str) -> np.ndarray:
        prefix = self.cfg.get(f"{kind}_prefix", "")
        kwargs = {}
        if self.cfg.get(f"{kind}_prompt_name"):
            kwargs["prompt_name"] = self.cfg[f"{kind}_prompt_name"]
        return self.model.encode(
            [prefix + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=kind == "doc",
            **kwargs,
        )

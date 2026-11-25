"""Dense retrieval: encode chunks once (cached as fp16 .npy), brute-force cosine search (PLAN-M2 T4).

An encoder has `model_id`, `max_tokens` and `encode(texts, kind) -> L2-normalized float array`, where kind is
"query" or "doc". `SentenceTransformerEncoder` is the real one; it imports sentence-transformers lazily so the
CPU-only Windows environment can run the tests with a fake encoder.
"""
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from trrag.data.types import Span

# Query/document prompts per model (model cards). prefix = prepended text; prompt_name = the model's own
# sentence-transformers prompt.
MODELS = {
    "BAAI/bge-m3": {"revision": "5617a9f61b", "max_tokens": 8192},
    "intfloat/multilingual-e5-large": {
        "revision": "3d7cfbdacd", "max_tokens": 512, "query_prefix": "query: ", "doc_prefix": "passage: ",
    },
    "Qwen/Qwen3-Embedding-0.6B": {"revision": "97b0c614be", "max_tokens": 8192, "query_prompt_name": "query"},
    "newmindai/Mursit-Large-TR-Retrieval": {"revision": "eb97c09f1d", "max_tokens": 8192},
    "trmteb/turkish-embedding-model": {"revision": None, "max_tokens": 512},
}


def cache_key(encoder, spans: Sequence[Span]) -> str:
    payload = json.dumps(
        [encoder.model_id, encoder.max_tokens, [(s.doc_id, s.start, s.end) for s in spans]], ensure_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class DenseIndex:
    def __init__(self, encoder, spans: Sequence[Span], texts: Sequence[str], cache_dir: Path):
        self.encoder = encoder
        key = cache_key(encoder, spans)
        path = Path(cache_dir) / encoder.model_id.replace("/", "__") / f"{key[:24]}.npy"
        if path.exists():
            self.emb = np.load(path).astype(np.float32)
        else:
            self.emb = np.asarray(encoder.encode(list(texts), "doc"), dtype=np.float32)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, self.emb.astype(np.float16))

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
        from sentence_transformers import SentenceTransformer

        cfg = MODELS[model_id]
        self.model_id = model_id
        self.cfg = cfg
        self.max_tokens = cfg["max_tokens"]
        self.batch_size = batch_size
        self.model = SentenceTransformer(
            model_id, revision=cfg.get("revision"), device=device, model_kwargs={"torch_dtype": "float16"}
        )
        self.model.max_seq_length = self.max_tokens

    def n_truncated(self, texts: Sequence[str]) -> int:
        """How many texts exceed the model's max length (they are cut when encoded)."""
        tok = self.model.tokenizer
        return sum(len(ids) > self.max_tokens for ids in tok(list(texts), add_special_tokens=True)["input_ids"])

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

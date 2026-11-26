"""Late chunking: encode a window of whole chunks at once, then mean-pool each chunk's tokens (PLAN-M4 T2).

The pure parts (`pack_windows`, `pool_spans`, `late_chunk_doc`) take a tokenizer and a forward function, so the
CPU tests run them with fakes. `LateChunkingEncoder` is the transformers implementation; it plugs into
`DenseIndex` after `bind(spans, doc_texts)`, with its settings in `signature` so the vector cache stays apart.
"""
from collections.abc import Callable, Sequence

import numpy as np

from trrag.data.types import Span
from trrag.retrieval.dense import MODELS


def pack_windows(n: int, n_tokens: Callable[[int, int], int], max_tokens: int):
    """Greedy windows (i, j) of whole consecutive chunks whose range costs <= max_tokens (n_tokens(i, j) is the
    cost of chunks i..j-1 as one input). A chunk too long on its own gets its own window and is listed in
    `oversize` (it is truncated by the encoder)."""
    windows, oversize, i = [], [], 0
    while i < n:
        j = i + 1
        if n_tokens(i, j) > max_tokens:
            oversize.append(i)
        else:
            while j < n and n_tokens(i, j + 1) <= max_tokens:
                j += 1
        windows.append((i, j))
        i = j
    return windows, oversize


def pool_spans(hidden: np.ndarray, offsets: Sequence[tuple[int, int]], spans: Sequence[tuple[int, int]]):
    """L2-normalized mean of the tokens overlapping each (start, end); empty-offset (special) tokens are skipped."""
    hidden = np.asarray(hidden, dtype=np.float32)
    starts = np.array([s for s, _ in offsets])
    ends = np.array([e for _, e in offsets])
    real = ends > starts
    out = np.zeros((len(spans), hidden.shape[1]), dtype=np.float32)
    for k, (a, b) in enumerate(spans):
        mask = real & (starts < b) & (ends > a)
        if not mask.any():
            raise ValueError(f"no token falls in span {(a, b)} (truncated window?)")
        v = hidden[mask].mean(axis=0)
        out[k] = v / np.linalg.norm(v)
    return out


def late_chunk_doc(doc_text: str, spans: Sequence[Span], tokenize, embed, max_tokens: int, prefix: str = "",
                   late: bool = True):
    """Vectors for one document's spans (in document order). late=False encodes every chunk alone (the control).

    tokenize(text) -> offsets including special tokens; embed(text) -> (offsets, hidden), truncated to max_tokens.
    """
    def window_text(i, j):
        return prefix + doc_text[spans[i].start : spans[j - 1].end]

    def n_tokens(i, j):
        return len(tokenize(window_text(i, j)))

    if late:
        windows, oversize = pack_windows(len(spans), n_tokens, max_tokens)
    else:
        windows = [(i, i + 1) for i in range(len(spans))]
        oversize = [i for i in range(len(spans)) if n_tokens(i, i + 1) > max_tokens]
    out = []
    for i, j in windows:
        offsets, hidden = embed(window_text(i, j))
        shift = len(prefix) - spans[i].start
        out.append(pool_spans(hidden, offsets, [(s.start + shift, s.end + shift) for s in spans[i:j]]))
    return np.vstack(out), oversize


class LateChunkingEncoder:
    """Mean-pooled transformers encoder. Documents: late (window of chunks) or naive (chunk alone) span pooling.
    Queries: mean over all tokens incl. specials, as sentence-transformers mean pooling does."""

    def __init__(self, model_id: str, late: bool, max_tokens: int | None = None, device: str = "cuda"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        cfg = MODELS[model_id]
        self.model_id, self.cfg, self.late, self.device = model_id, cfg, late, device
        self.max_tokens = max_tokens or cfg["max_tokens"]
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=cfg["revision"])
        self.model = AutoModel.from_pretrained(model_id, revision=cfg["revision"],
                                               dtype=getattr(torch, cfg["dtype"])).to(device).eval()
        self.signature = {"revision": cfg["revision"], "dtype": cfg["dtype"], "late": late,
                          "pooling": "span-mean", "query_pooling": "mean", "window": self.max_tokens,
                          "prefixes": [cfg.get("query_prefix", ""), cfg.get("doc_prefix", "")],
                          "code": 1}  # bump when pool_spans / late_chunk_doc change (M4 T5 review L2)
        self.bound = None
        self.oversize = None  # known only when documents were encoded, not on a vector-cache hit

    def describe(self) -> dict:
        p = next(self.model.parameters())
        return {"dtype": str(p.dtype), "late": self.late, "window": self.max_tokens, "pooling": "span-mean",
                "revision": self.cfg["revision"], "oversize_chunks": self.oversize}

    def bind(self, spans: Sequence[Span], doc_texts: dict[str, str]):
        self.bound = (list(spans), doc_texts)

    def n_truncated(self, texts) -> int:
        return self.oversize

    def _tokenize(self, text):
        return self.tokenizer(text, return_offsets_mapping=True)["offset_mapping"]

    def _embed(self, text):
        import torch

        enc = self.tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=self.max_tokens,
                             return_tensors="pt")
        offsets = [tuple(x) for x in enc.pop("offset_mapping")[0].tolist()]
        with torch.no_grad():
            hidden = self.model(**enc.to(self.device)).last_hidden_state[0].float().cpu().numpy()
        return offsets, hidden

    def encode(self, texts: Sequence[str], kind: str) -> np.ndarray:
        if kind == "query":
            return self._encode_queries(texts)
        spans, doc_texts = self.bound
        if [doc_texts[s.doc_id][s.start : s.end] for s in spans] != list(texts):
            raise ValueError("texts do not match the bound spans")
        from tqdm import tqdm

        by_doc: dict[str, list[int]] = {}
        for k, s in enumerate(spans):
            by_doc.setdefault(s.doc_id, []).append(k)
        out = np.zeros((len(spans), self.model.config.hidden_size), dtype=np.float32)
        self.oversize = 0
        for d, ks in tqdm(by_doc.items(), desc="docs"):
            ks = sorted(ks, key=lambda k: spans[k].start)
            vecs, over = late_chunk_doc(doc_texts[d], [spans[k] for k in ks], self._tokenize, self._embed,
                                        self.max_tokens, self.cfg.get("doc_prefix", ""), self.late)
            out[ks] = vecs
            self.oversize += len(over)
        return out

    def _encode_queries(self, texts, batch_size: int = 64):
        import torch

        prefix = self.cfg.get("query_prefix", "")
        out = []
        for b in range(0, len(texts), batch_size):
            enc = self.tokenizer([prefix + t for t in texts[b : b + batch_size]], padding=True, truncation=True,
                                 max_length=512, return_tensors="pt").to(self.device)
            with torch.no_grad():
                h = self.model(**enc).last_hidden_state.float()
            m = enc["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1)
            out.append(torch.nn.functional.normalize(v, dim=-1).cpu().numpy())
        return np.vstack(out)

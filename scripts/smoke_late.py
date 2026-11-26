"""Late chunking smoke test on 3 documents, one longer than 8k tokens (PLAN-M4 T4).

Usage (WSL): ~/venvs/trrag/bin/python scripts/smoke_late.py   -> results/m4/late_smoke.json
Checks: late vectors are close to, but not equal to, the naive span-mean ones; our mean-pooled e5 queries match
sentence-transformers e5 (same pooling); peak VRAM and seconds per model.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_m2 as m2  # noqa: E402

from trrag.retrieval.late import LateChunkingEncoder  # noqa: E402

ROOT = m2.ROOT
docs, by_doc, dev = m2.load_dev()
offsets = m2.doc_offsets(docs)
by_len = sorted(docs, key=lambda d: len(offsets[d]))
picks = [by_len[len(by_len) // 2], by_len[-60], by_len[-1]]  # median, ~8k, longest
sub = {d: docs[d] for d in picks}
spans = m2.chunk_corpus("struct-256", sub, by_doc, offsets)
doc_texts = {d: sub[d].text for d in sub}
texts = [doc_texts[s.doc_id][s.start : s.end] for s in spans]
queries = [q.text for q in dev[:8]]
out = {"docs": {d: len(offsets[d]) for d in picks}, "chunks": len(spans)}

for alias, model_id in (("e5", "intfloat/multilingual-e5-large"), ("bge-m3", "BAAI/bge-m3")):
    vec = {}
    for late in (False, True):
        torch.cuda.reset_peak_memory_stats()
        enc = LateChunkingEncoder(model_id, late=late)
        enc.bind(spans, doc_texts)
        t0 = time.time()
        vec[late] = enc.encode(texts, "doc")
        info = enc.describe() | {"seconds": round(time.time() - t0, 1),
                                 "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        out[f"{alias}-{'late' if late else 'naive-mean'}"] = info
        if late:
            q_ours = enc.encode(queries, "query")
        del enc
        torch.cuda.empty_cache()
    cos = (vec[True] * vec[False]).sum(1)
    out[f"{alias}-late-vs-naive-cos"] = {"min": round(float(cos.min()), 4), "median": round(float(np.median(cos)), 4),
                                         "max": round(float(cos.max()), 4)}
    if alias == "e5":
        from trrag.retrieval.dense import SentenceTransformerEncoder

        st = SentenceTransformerEncoder(model_id)
        q_st = st.encode(queries, "query")
        out["e5-query-ours-vs-st-cos-min"] = round(float((q_ours * q_st).sum(1).min()), 5)
        del st
        torch.cuda.empty_cache()
    print(alias, json.dumps({k: v for k, v in out.items() if k.startswith(alias)}), flush=True)

path = ROOT / "results" / "m4" / "late_smoke.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
print("wrote", path)

"""Load every RQ5 reranker once in the GPU env and record what was loaded (PLAN-M3 T2).

Usage (WSL): ~/venvs/trrag/bin/python scripts/smoke_rerankers.py
Writes results/m3/rerankers.json; doubles as the model download.
"""
import io
import json
import logging
import time
import warnings
from pathlib import Path

import torch

from trrag.retrieval.rerank import RERANKERS, make_reranker

ROOT = Path(__file__).resolve().parent.parent
QUERY = "Türkiye'nin başkenti neresidir?"
DOCS = [
    "Ankara, Türkiye Cumhuriyeti'nin başkentidir ve İç Anadolu Bölgesi'nde yer alır.",
    "İzmir, Ege kıyısında bir liman şehridir; ılık bir iklime sahiptir.",
    "Kışın dağlarda kayak yapılır, yazın ise sahillerde güneşlenilir.",
]
out = {}
for model_id in RERANKERS:
    t0 = time.time()
    log = io.StringIO()
    handler = logging.StreamHandler(log)
    logging.getLogger("transformers").addHandler(handler)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rr = make_reranker(model_id, batch_size=8)
    logging.getLogger("transformers").removeHandler(handler)
    load_s = time.time() - t0
    scores = rr.score([(QUERY, d) for d in DOCS])
    tok = rr.tokenizer if hasattr(rr, "tokenizer") else rr.model.tokenizer
    info = rr.describe() | {
        "revision": RERANKERS[model_id]["revision"],
        "load_seconds": round(load_s, 1),
        "scores": [round(s, 4) for s in scores],
        "relevant_ranked_first": scores[0] > max(scores[1:]),
        "load_warnings": sorted({str(w.message)[:160] for w in caught}),
        # a randomly initialized classification head would make the scores meaningless (M3 T4 review)
        "newly_initialized_weights": "newly initialized" in log.getvalue(),
        "turkish_tokens": tok.tokenize("şğıİöçü Başkenti Ilık"),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    out[model_id] = info
    print(model_id, json.dumps(info, ensure_ascii=False), flush=True)
    del rr
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
path = ROOT / "results" / "m3" / "rerankers.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", path)

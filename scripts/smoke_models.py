"""Load every RQ3 embedder once in the GPU env and record what was loaded (M2 review, MEDIUM 4).

Usage (WSL): ~/venvs/trrag/bin/python scripts/smoke_models.py
Writes results/m2/models.json; doubles as the model download.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from trrag.retrieval.dense import MODELS, SentenceTransformerEncoder

ROOT = Path(__file__).resolve().parent.parent
out = {}
for model_id in MODELS:
    t0 = time.time()
    enc = SentenceTransformerEncoder(model_id, batch_size=8)
    load_s = time.time() - t0
    q = enc.encode(["Türkiye'nin başkenti neresidir?"], "query")
    d = enc.encode(["Ankara, Türkiye Cumhuriyeti'nin başkentidir.", "İzmir Ege kıyısında bir şehirdir."], "doc")
    sims = (q @ d.T)[0]
    info = enc.describe() | {
        "configured": MODELS[model_id],
        "effective_max_tokens": enc.max_tokens,
        "dim": int(q.shape[1]),
        "load_seconds": round(load_s, 1),
        "sim_relevant": round(float(sims[0]), 4),
        "sim_irrelevant": round(float(sims[1]), 4),
        "norms_ok": bool(np.allclose(np.linalg.norm(d, axis=1), 1, atol=1e-2)),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    out[model_id] = info
    print(model_id, json.dumps(info, ensure_ascii=False), flush=True)
    del enc
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
path = ROOT / "results" / "m2" / "models.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", path)

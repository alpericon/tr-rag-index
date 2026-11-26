"""Late chunking diagnostic (M4 T7): do late chunk vectors of one document collapse together?

Usage (WSL): ~/venvs/trrag/bin/python scripts/diag_late.py  -> results/m4/late_diag.json
For 40 dev documents (seeded) and their dev questions: mean pairwise cosine between chunks of the same document,
and whether the question's best chunk *within its own document* overlaps its gold span, and whether its best chunk
across the 40 documents comes from the right document (document-level ranking), naive-mean vs late.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_m2 as m2  # noqa: E402

from trrag.retrieval.late import LateChunkingEncoder  # noqa: E402

docs, by_doc, dev = m2.load_dev()
offsets = m2.doc_offsets(docs)
qs_by_doc = {}
for q in dev:
    qs_by_doc.setdefault(q.doc_id, []).append(q)
picks = sorted(random.Random("diag-late").sample(sorted(qs_by_doc), 40))
sub = {d: docs[d] for d in picks}
spans = m2.chunk_corpus("struct-256", sub, by_doc, offsets)
doc_texts = {d: sub[d].text for d in sub}
texts = [doc_texts[s.doc_id][s.start : s.end] for s in spans]
idx = {}
for k, s in enumerate(spans):
    idx.setdefault(s.doc_id, []).append(k)
qs = [q for d in picks for q in qs_by_doc[d]]
out = {"docs": len(picks), "chunks": len(spans), "questions": len(qs)}


def gold_overlap(q, s):
    return any(g.start < s.end and s.start < g.end for g in q.gold)


for alias, model_id in (("e5", "intfloat/multilingual-e5-large"), ("bge-m3", "BAAI/bge-m3")):
    for late in (False, True):
        enc = LateChunkingEncoder(model_id, late=late)
        enc.bind(spans, doc_texts)
        v = enc.encode(texts, "doc")
        qv = enc.encode([q.text for q in qs], "query")
        intra = []
        for d, ks in idx.items():
            if len(ks) > 1:
                m = v[ks] @ v[ks].T
                intra.append((m.sum() - len(ks)) / (len(ks) * (len(ks) - 1)))
        hit = doc_hit = 0
        for q, x in zip(qs, qv, strict=True):
            ks = idx[q.doc_id]
            best = ks[int(np.argmax(v[ks] @ x))]
            hit += gold_overlap(q, spans[best])
            doc_hit += spans[int(np.argmax(v @ x))].doc_id == q.doc_id  # across all 40 documents' chunks
        key = f"{alias}-{'late' if late else 'naive-mean'}"
        out[key] = {"intra_doc_cos_mean": round(float(np.mean(intra)), 4),
                    "in_doc_top1_gold": round(100 * hit / len(qs), 2),
                    "top1_chunk_from_right_doc": round(100 * doc_hit / len(qs), 2)}
        print(key, out[key], flush=True)
        del enc
        torch.cuda.empty_cache()

path = m2.ROOT / "results" / "m4" / "late_diag.json"
path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
print(json.dumps(out))

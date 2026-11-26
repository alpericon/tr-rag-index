"""Sanity check for the Turkish Qwen reranker scorer (M3 review LOW): its own model-card ranking example.

The model card ranks five telecom statements against the first one; the paraphrase (index 0) should come first.
Usage (WSL): ~/venvs/trrag/bin/python scripts/check_seroe_qwen.py  -> results/m3/seroe_qwen_check.json
"""
import json
from pathlib import Path

from trrag.retrieval.rerank import RERANKERS, make_reranker

MODEL = "seroe/Qwen3-Reranker-0.6B-turkish-triplet"
QUERY = "Yeni Red Business VIP tarifesi, yüksek veri ve dakika ihtiyaçları olan işletmeler için tasarlanmış bir premium seçenektir."
DOCS = [
    "Red Business VIP, işletmelerin yoğun veri ve konuşma ihtiyaçlarını karşılamak için geliştirilmiş bir üst düzey tarifedir.",
    "Vodafone'un Yeni Uyumlu Hoşgeldin Kampanyası, 12+12 ay taahhüt veren abonelere belirli tarifelerde ilk 12 ay için 20 TL, ikinci 12 ay için 15 TL indirim sağlamaktadır.",
    "Vodafone'un Kolay Paketleri, faturasız hat kullanıcıları için tasarlanmış olup, TL yükleme zorunluluğu olmadan satın alınabilir ve otomatik yenileme yapılmaz.",
    "Vodafone, Samsung Galaxy Note 3 cihazını Red tarifeleriyle birleştirerek, aylık ek ödeme planları ve kampanya kodlarıyla müşterilere sunmuştur.",
    "Vodafone'un sona eren kampanyaları arasında yer alan Red Elite Extra tarifesi, 36 aylık taahhütle 40 TL'den başlayıp 165 TL'ye kadar fiyatlandırılmıştır.",
]
rr = make_reranker(MODEL, batch_size=8)
scores = rr.score([(QUERY, d) for d in DOCS])
order = sorted(range(len(DOCS)), key=lambda i: -scores[i])
out = {"model": MODEL, "revision": RERANKERS[MODEL]["revision"], "scores": [round(s, 4) for s in scores],
       "order": order, "paraphrase_ranked_first": order[0] == 0}
path = Path(__file__).resolve().parent.parent / "results" / "m3" / "seroe_qwen_check.json"
path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(out, ensure_ascii=False))

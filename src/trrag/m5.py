"""M5 test run: the pre-registered comparisons and the decision rule (PLAN-M5 "Sabit kararlar", design §4).

FAMILIES lists, per Holm family, the (candidate, reference) pairs as (rq results dir, chunking, run name) and the
metrics they are tested on. They are the dev report tables of M2–M4, fixed before any test result is seen.
"""
from collections.abc import Mapping, Sequence

from trrag.eval.stats import holm, paired_bootstrap_ci
from trrag.experiment import paired_compare
from trrag.retrieval.rerank import RERANKERS, config_name

SEED = 20261125
S256 = "struct-256"
E5 = "intfloat/multilingual-e5-large"
BGE_RR = "BAAI/bge-reranker-v2-m3"
RQ1_CANDIDATES = ["fixed-128", "fixed-256", "fixed-512", "fixed-1024", "fixed-256-o64", "struct-256", "struct-512"]
BOTH = ["hit", "answer_in_context"]


def _rq1(retriever):
    return {"metrics": ["answer_in_context"],
            "pairs": [(("rq1", c, retriever), ("rq1", "ragturk", retriever)) for c in RQ1_CANDIDATES]}


def _s(rq, name):
    return (rq, S256, name)


C0 = config_name("hybrid:bm25-lemma+e5", BGE_RR)
C1 = config_name("hybrid:ctx-bm25-lemma+ctx-e5", BGE_RR)
C2 = config_name("hybrid:bm25-lemma+late-e5", BGE_RR)  # late-e5: the dev choice, not re-selected on test
C3 = config_name("hybrid:ctx-bm25-lemma+late-e5", BGE_RR)
RERANK_CTX = f"hybrid:ctx-bm25-lemma+ctx-e5+rerank-ctx:{BGE_RR}"

FAMILIES = {
    "rq1-bm25-raw": _rq1("bm25-raw"),
    "rq1-bge-m3": _rq1("bge-m3"),
    "rq2": {"metrics": ["hit"], "pairs": [
        (_s("rq2", n), _s("rq2", "bm25-raw")) for n in
        ["bm25-stem", "bm25-lemma", "hybrid:bm25-raw+bge-m3", "hybrid:bm25-stem+bge-m3", "hybrid:bm25-lemma+bge-m3"]]},
    "rq3": {"metrics": ["hit"], "pairs": [
        (_s("rq3", n), _s("rq3", "bge-m3")) for n in
        [E5, "Qwen/Qwen3-Embedding-0.6B", "newmindai/Mursit-Large-TR-Retrieval", "trmteb/turkish-embedding-model"]]},
    "rq3-hybrid": {"metrics": BOTH, "pairs": [(_s("rq3", f"hybrid:bm25-lemma+{E5}"), _s("rq3", E5))]},
    "rq5": {"metrics": BOTH, "pairs": [
        *((_s("rq5", config_name(E5, r)), _s("rq5", E5)) for r in RERANKERS),
        (_s("rq5", config_name(f"hybrid:bm25-lemma+{E5}", BGE_RR)), _s("rq5", E5))]},
    "rq4-components": {"metrics": BOTH, "pairs": [
        (_s("rq4-ctx", "ctx-bm25-lemma"), _s("rq4-ctx", "bm25-lemma")),
        (_s("rq4-ctx", "ctx-e5"), _s("rq4-ctx", "e5")),
        (_s("rq4-ctx", "hybrid:ctx-bm25-lemma+ctx-e5"), _s("rq4-ctx", "hybrid:bm25-lemma+e5")),
        (_s("rq4-late", "late-e5"), _s("rq4-late", "e5")),
        (_s("rq4-late", "late-e5"), _s("rq4-late", "naive-mean-e5")),
        (_s("rq4-late", "late-bge-m3"), _s("rq4-late", "naive-mean-bge-m3")),
        (_s("rq4-late", "late-bge-m3"), _s("rq4-late", "bge-m3")),
        (_s("rq4-late", "naive-mean-bge-m3"), _s("rq4-late", "bge-m3"))]},
    "rq4-pipeline": {"metrics": BOTH, "pairs": [
        (_s("rq4-pipeline", n), _s("rq4-pipeline", C0)) for n in (C1, C2, C3, RERANK_CTX)]},
}

# The test counterparts of the dev selections (PLAN-M5 "Ana iddialar"); the other pairs are secondary.
PRIMARY = [
    ("rq1-bm25-raw", (("rq1", S256, "bm25-raw"), ("rq1", "ragturk", "bm25-raw"))),
    ("rq1-bge-m3", (("rq1", S256, "bge-m3"), ("rq1", "ragturk", "bge-m3"))),
    ("rq2", (_s("rq2", "bm25-lemma"), _s("rq2", "bm25-raw"))),
    ("rq3", (_s("rq3", E5), _s("rq3", "bge-m3"))),
    ("rq5", (_s("rq5", config_name(E5, BGE_RR)), _s("rq5", E5))),
    ("rq4-pipeline", (_s("rq4-pipeline", C1), _s("rq4-pipeline", C0))),
    ("rq4-components", (_s("rq4-ctx", "ctx-bm25-lemma"), _s("rq4-ctx", "bm25-lemma"))),
]


def decision_label(diff_points: float, p_holm: float) -> str:
    """Design §4: recommended iff +2 points or more and Holm p < 0.05."""
    if p_holm < 0.05:
        if diff_points >= 2:
            return "önerilir"
        if diff_points <= -2:
            return "zarar veriyor"
        return "anlamlı, eşiğin altında"
    return "anlamlı değil"


def family_rows(records: Mapping[tuple, Sequence[dict]], family: dict, metric: str, n_boot: int = 10_000,
                seed: int = SEED) -> list[dict]:
    """One row per pair: n, wins, losses, difference in points with its paired bootstrap 95% interval, exact
    McNemar p, Holm p within the family, and the decision label. Questions without a value are left out."""
    rows = []
    for a, b in family["pairs"]:
        x = paired_compare(records[a], records[b], metric)
        rb = {r["qid"]: r[metric] for r in records[b]}
        both = [(r[metric], rb[r["qid"]]) for r in records[a] if r[metric] is not None and rb[r["qid"]] is not None]
        mean, lo, hi = paired_bootstrap_ci([float(u) for u, _ in both], [float(v) for _, v in both], n_boot, seed)
        rows.append({"candidate": a, "reference": b, **x, "diff": round(100 * mean, 2), "_diff": 100 * mean,
                     "ci": (round(100 * lo, 2), round(100 * hi, 2))})
    for row, p in zip(rows, holm([r["p"] for r in rows]) if rows else []):
        row["p_holm"] = p
        row["label"] = decision_label(row.pop("_diff"), p)  # label on the exact value, not the shown one
    return rows

"""Score rankings question by question and summarize (PLAN-M2 T5)."""
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence

from trrag.data.types import Question, Span
from trrag.eval.coverage import answer_in_context, coverage_at_budget
from trrag.eval.ranking import gain, mrr, ndcg_at_k

# Primary budget 512 (design §4): at 1024 half of the dev documents fit whole, so a random within-document
# order already scores ~81%. 1024 and 2048 are recorded as secondary metrics.
BUDGET = 512
SECONDARY_BUDGETS = (1024, 2048)


def assert_dev_only(qids: Sequence[str], split: Mapping[str, Sequence[str]]) -> None:
    """Fail loudly unless every question comes from a dev-split article (design §3: test is run once, in M5)."""
    dev_docs = set(split["dev"])
    leaked = [q for q in qids if q.split("#")[0] not in dev_docs]
    if leaked:
        raise ValueError(f"non-dev questions passed to a dev run: {leaked[:5]}")


def evaluate(questions: Sequence[Question], spans: Sequence[Span], rankings: Mapping[str, Sequence[int]],
             texts: Mapping[str, str], token_offsets, budget: int = BUDGET,
             secondary: Sequence[int] = SECONDARY_BUDGETS) -> list[dict]:
    by_doc = defaultdict(list)
    for s in spans:
        by_doc[s.doc_id].append(s)
    records = []
    for q in questions:
        ranked = [spans[i] for i in rankings[q.qid]]
        cov = coverage_at_budget(ranked, q.gold, budget, texts, token_offsets)
        pool = [s for s in by_doc[q.doc_id] if gain(s, q.gold) > 0]
        rec = {
            "qid": q.qid,
            "category": q.category,
            "hit": cov.hit,
            "span_recall": cov.span_recall,
            "answer_in_context": (
                answer_in_context(ranked, q.answer_spans, budget, texts, token_offsets) if q.answer_spans else None
            ),
            "answer_single": len(q.answer_spans) == 1,
            "ndcg10": ndcg_at_k(ranked, q.gold, pool, k=10),
            "mrr": mrr(ranked, q.gold),
            "tokens_used": cov.tokens_used,
        }
        for b in secondary:
            rec[f"hit@{b}"] = coverage_at_budget(ranked, q.gold, b, texts, token_offsets).hit
            rec[f"answer@{b}"] = (
                answer_in_context(ranked, q.answer_spans, b, texts, token_offsets) if q.answer_spans else None
            )
        records.append(rec)
    return records


def summarize(records: Sequence[dict]) -> dict:
    out = {}
    for cat in ("ALL", "FACTUAL", "INTERPRETATION"):
        rs = [r for r in records if cat == "ALL" or r["category"] == cat]
        if not rs:
            continue
        ans = [r["answer_in_context"] for r in rs if r["answer_in_context"] is not None]
        single = [r["answer_in_context"] for r in rs if r["answer_in_context"] is not None and r["answer_single"]]
        out[cat] = {
            "n": len(rs),
            "hit": round(100 * statistics.fmean(r["hit"] for r in rs), 2),
            "span_recall": round(100 * statistics.fmean(r["span_recall"] for r in rs), 2),
            "ndcg10": round(statistics.fmean(r["ndcg10"] for r in rs), 4),
            "mrr": round(statistics.fmean(r["mrr"] for r in rs), 4),
            "n_answer": len(ans),
            "answer_in_context": round(100 * statistics.fmean(ans), 2) if ans else None,
            "answer_in_context_single": round(100 * statistics.fmean(single), 2) if single else None,
        }
        for key in sorted({k for r in rs for k in r if k.startswith(("hit@", "answer@"))}):
            vals = [r[key] for r in rs if r.get(key) is not None]
            out[cat][key] = round(100 * statistics.fmean(vals), 2) if vals else None
    return out

"""M0 data report and oracle check (PLAN-M0 T6).

Writes results/m0_data_report.{json,md}. No retrieval model is run: the only rankings are
  - oracle-chunks:  the question's own RAGTurk gold chunks, in file order (sanity: unlimited budget -> 100%)
  - oracle-regions: the merged gold regions themselves (the metric's ceiling at each budget)
  - random:         64 random corpus chunks (the floor), 5 seeds
  - single-chunk:   fixed-size token windows (64..1024), only the single best window retrieved — shows how
                    much each metric depends on chunk size (M0 review finding 1)
Usage: uv run python scripts/check_gold.py
"""
import json
import random
import statistics
from collections import Counter
from pathlib import Path

from trrag.data.corpus import RAGTURK_DIR, load_ragturk
from trrag.data.types import Span
from trrag.eval.coverage import answer_in_context, coverage_at_budget
from trrag.eval.tokens import qwen_token_offsets

ROOT = Path(__file__).resolve().parent.parent
BUDGETS = [512, 1024, 2048]
UNLIMITED = 10**9
RANDOM_SEEDS = [0, 1, 2, 3, 4]
RANDOM_K = 64
WINDOW_SIZES = [64, 128, 256, 512, 1024]
CEILING_BUDGET = 1024


def windows(doc_id: str, doc_offsets, n: int) -> list[Span]:
    """Consecutive windows of n reference tokens over a document (a probe, not an RQ1 chunker)."""
    o = doc_offsets
    return [Span(doc_id, o[i][0], o[min(i + n, len(o)) - 1][1]) for i in range(0, len(o), n)]


def overlap(s: Span, spans) -> int:
    return sum(max(0, min(s.end, g.end) - max(s.start, g.start)) for g in spans if g.doc_id == s.doc_id)


def contains_answer(s: Span, answer_spans) -> bool:
    return any(s.doc_id == a.doc_id and s.start <= a.start and a.end <= s.end for a in answer_spans)


def pct(values, ps=(50, 90, 99)):
    v = sorted(values)
    out = {f"p{p}": v[min(len(v) - 1, int(len(v) * p / 100))] for p in ps}
    out.update(mean=round(statistics.fmean(v), 1), max=v[-1])
    return out


def offset_kinds():
    kinds = Counter()
    for path in sorted(RAGTURK_DIR.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        text = raw["article"]["content"]
        for c in raw["chunks"]:
            s, e = int(c["start_char"]), int(c["end_char"])
            piece = text[s:e]
            if piece == c["content"]:
                kinds["exact"] += 1
            elif piece.strip() and piece.strip() == c["content"].strip():
                kinds["narrowed"] += 1
            else:
                kinds["error"] += 1
    return {k: kinds[k] for k in ("exact", "narrowed", "error")}


def rate(results, key):
    return round(100 * sum(getattr(r, key) for r in results) / len(results), 2)


def main() -> None:
    docs, chunks, questions = load_ragturk()
    texts = {d: doc.text for d, doc in docs.items()}
    offsets = qwen_token_offsets()
    ntok = lambda s: len(offsets(texts[s.doc_id][s.start : s.end]))
    split = json.loads((ROOT / "data" / "splits" / "ragturk_wiki.json").read_text(encoding="utf-8"))
    chunk_by_id = {(c.doc_id, c.chunk_id): c for c in chunks}
    raw_gold = {}  # qid -> the question's RAGTurk gold chunks, file order
    for path in sorted(RAGTURK_DIR.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        did = raw["article"]["id"]
        for i, q in enumerate(raw["questions"]["items"]):
            raw_gold[f"{did}#q{i}"] = [chunk_by_id[(did, cid)].span for cid in q["related_chunk_ids"]]

    report = {
        "n_docs": len(docs),
        "n_chunks": len(chunks),
        "n_questions": len(questions),
        "questions_by_category": dict(Counter(q.category for q in questions)),
        "split": {"docs": split["n_docs"], "questions": split["n_questions"]},
        "chunk_offsets": offset_kinds(),
        "doc_chars": pct([len(d.text) for d in docs.values()]),
        "doc_tokens": pct([len(offsets(d.text)) for d in docs.values()]),
        "chunk_tokens": pct([ntok(c.span) for c in chunks]),
        "gold_chunks_per_question": dict(sorted(Counter(len(v) for v in raw_gold.values()).items())),
        "gold_regions_per_question": dict(sorted(Counter(len(q.gold) for q in questions).items())),
        "gold_region_chars": pct([len(g) for q in questions for g in q.gold]),
        "gold_region_tokens": pct([ntok(g) for q in questions for g in q.gold]),
        "gold_tokens_per_question": pct([sum(ntok(g) for g in q.gold) for q in questions]),
    }

    def run(name, ranker, budgets):
        out = {}
        for b in budgets:
            label = "unlimited" if b == UNLIMITED else str(b)
            rs = {q.qid: coverage_at_budget(ranker(q), q.gold, b, texts, offsets) for q in questions}
            for cat in ("ALL", "FACTUAL", "INTERPRETATION"):
                sub = [rs[q.qid] for q in questions if cat == "ALL" or q.category == cat]
                out[f"{label}/{cat}"] = {
                    "hit": rate(sub, "hit"),
                    "hit_all": rate(sub, "hit_all"),
                    "hit_any": rate(sub, "hit_any"),
                    "span_recall": round(100 * statistics.fmean(r.span_recall for r in sub), 2),
                }
        report.setdefault("oracle", {})[name] = out

    run("oracle_chunks", lambda q: raw_gold[q.qid], [UNLIMITED, *BUDGETS])
    run("oracle_regions", lambda q: list(q.gold), BUDGETS)

    spans = [c.span for c in chunks]
    floor = {}
    for b in BUDGETS:
        per_seed = []
        for seed in RANDOM_SEEDS:
            rng = random.Random(seed)
            rs = [coverage_at_budget(rng.sample(spans, RANDOM_K), q.gold, b, texts, offsets) for q in questions]
            per_seed.append(rate(rs, "hit"))
        floor[str(b)] = {"hit_mean": round(statistics.fmean(per_seed), 3), "per_seed": per_seed}
    report["random_floor"] = floor

    # --- RQ1 second metric: answer text in context (eligible = answer occurs verbatim inside the gold) ---
    where = {d: k for k in ("dev", "test") for d in split[k]}
    eligible = [q for q in questions if q.answer_spans]
    report["answer_eligible"] = {
        f"{cat}/{s}": sum(1 for q in eligible if q.category == cat and where[q.doc_id] == s)
        for cat in ("FACTUAL", "INTERPRETATION")
        for s in ("dev", "test")
    }
    # Robustness subset (review 2, finding 3): the answer occurs exactly once inside the gold, so an
    # incidental repeat (e.g. a year) cannot score the hit.
    report["answer_eligible_single_occurrence"] = {
        s: sum(1 for q in eligible if len(q.answer_spans) == 1 and where[q.doc_id] == s) for s in ("dev", "test")
    }
    report["answer_oracle"] = {
        str(b): round(
            100 * statistics.fmean(answer_in_context(list(q.gold), q.answer_spans, b, texts, offsets) for q in eligible),
            2,
        )
        for b in BUDGETS
    }

    # --- Single best window per size, Hit@1024 under both metrics (review finding 1) ---
    doc_offsets = {d: offsets(t) for d, t in texts.items()}
    ceilings = {}
    for n in WINDOW_SIZES:
        win = {d: windows(d, doc_offsets[d], n) for d in texts}
        hit = {"FACTUAL": [], "INTERPRETATION": []}
        ans, ans_single = [], []
        for q in questions:
            by_gold = max(win[q.doc_id], key=lambda s: overlap(s, q.gold))
            hit[q.category].append(coverage_at_budget([by_gold], q.gold, CEILING_BUDGET, texts, offsets).hit)
            if q.answer_spans:
                best = max(win[q.doc_id], key=lambda s: (contains_answer(s, q.answer_spans), overlap(s, q.gold)))
                ok = answer_in_context([best], q.answer_spans, CEILING_BUDGET, texts, offsets)
                ans.append(ok)
                if len(q.answer_spans) == 1:
                    ans_single.append(ok)
        both = hit["FACTUAL"] + hit["INTERPRETATION"]
        ceilings[str(n)] = {
            "hit/ALL": round(100 * statistics.fmean(both), 2),
            "hit/FACTUAL": round(100 * statistics.fmean(hit["FACTUAL"]), 2),
            "hit/INTERPRETATION": round(100 * statistics.fmean(hit["INTERPRETATION"]), 2),
            "answer_in_context": round(100 * statistics.fmean(ans), 2),
            "answer_in_context_single": round(100 * statistics.fmean(ans_single), 2),
        }
    report["single_chunk_ceiling_at_1024"] = ceilings

    # T6 done criteria, checked rather than asserted in prose.
    assert report["chunk_offsets"]["error"] == 0, report["chunk_offsets"]
    unlimited = report["oracle"]["oracle_chunks"]["unlimited/ALL"]
    assert unlimited["hit"] == 100.0 and unlimited["span_recall"] == 100.0, unlimited

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "m0_data_report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    (out_dir / "m0_data_report.md").write_text(to_markdown(report), encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1, ensure_ascii=False))


def to_markdown(r) -> str:
    def row(name, d):
        return f"| {name} | " + " | ".join(str(d[k]) for k in ("p50", "p90", "p99", "mean", "max")) + " |"

    lines = [
        "# M0 data report: RAGTurk Wikipedia part",
        "",
        "Generated by `scripts/check_gold.py`; numbers also in `m0_data_report.json`.",
        "",
        "## Counts",
        "",
        f"- Documents: {r['n_docs']:,}; chunks (RAGTurk's own): {r['n_chunks']:,}; questions: {r['n_questions']:,}",
        f"- By category: {r['questions_by_category']}",
        f"- Split (docs): {r['split']['docs']}; split (questions): {r['split']['questions']}",
        f"- Chunk offsets: {r['chunk_offsets']} (narrowed = stored offsets included edge whitespace; "
        "the script asserts error = 0)",
        "",
        "## Lengths (Qwen3 tokens unless noted)",
        "",
        "| | p50 | p90 | p99 | mean | max |",
        "|---|---|---|---|---|---|",
        row("document chars", r["doc_chars"]),
        row("document tokens", r["doc_tokens"]),
        row("RAGTurk chunk tokens", r["chunk_tokens"]),
        row("gold region chars", r["gold_region_chars"]),
        row("gold region tokens", r["gold_region_tokens"]),
        row("gold tokens per question", r["gold_tokens_per_question"]),
        "",
        f"- Gold chunks per question (raw): {r['gold_chunks_per_question']}",
        f"- Gold regions per question (after merging): {r['gold_regions_per_question']}",
        "",
        "## Oracle and floor (% of all questions)",
        "",
        "`hit` is the primary metric (design §4, option A): >= 50% of the question's gold characters, pooled.",
        "",
        "| Ranking | Budget | Questions | **hit** | hit_all | hit_any | span_recall |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, by_b in r["oracle"].items():
        for key, m in by_b.items():
            b, cat = key.split("/")
            lines.append(
                f"| {name} | {b} | {cat} | **{m['hit']}** | {m['hit_all']} | {m['hit_any']} | {m['span_recall']} |"
            )
    lines += ["", "| Random (64 chunks, 5 seeds) | Budget | hit mean | per seed |", "|---|---|---|---|"]
    for b, m in r["random_floor"].items():
        lines.append(f"| random | {b} | {m['hit_mean']} | {m['per_seed']} |")
    lines += [
        "",
        "## RQ1 primary metric: answer text in context",
        "",
        "Eligible questions (answer, stripped of whitespace and trailing ./!, occurs verbatim inside the gold): "
        + ", ".join(f"{k} {v}" for k, v in r["answer_eligible"].items()),
        "",
        "Robustness subset, answer occurs exactly once inside the gold: "
        + ", ".join(f"{k} {v}" for k, v in r["answer_eligible_single_occurrence"].items()),
        "",
        "Oracle (gold regions as the ranking): "
        + ", ".join(f"B={b}: {v}%" for b, v in r["answer_oracle"].items()),
        "",
        "## Chunk-size dependence (M0 review finding 1)",
        "",
        f"Fixed-size token windows; only the single best window is retrieved; budget {CEILING_BUDGET}.",
        "`hit` needs half of the chunk-sized gold region, so small windows cannot reach it alone;",
        "`answer_in_context` needs only the answer text; it is RQ1's primary metric (design §4).",
        "",
        "| Window (tokens) | hit ALL | hit FACTUAL | hit INTERPRETATION | answer_in_context | answer, single occurrence |",
        "|---|---|---|---|---|---|",
    ]
    for n, m in r["single_chunk_ceiling_at_1024"].items():
        lines.append(
            f"| {n} | {m['hit/ALL']} | {m['hit/FACTUAL']} | {m['hit/INTERPRETATION']} "
            f"| {m['answer_in_context']} | {m['answer_in_context_single']} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()

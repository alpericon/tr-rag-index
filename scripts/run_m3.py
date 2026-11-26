"""M3 runs on D1 dev: RQ5 rerankers (PLAN-M3 T3, T5).

  python scripts/run_m3.py rq5 [--limit N] [--base RETRIEVER] [--rerankers a,b]
  python scripts/run_m3.py rq5-hybrid          # best reranker on the hybrid (bm25-lemma + e5) pool
  python scripts/run_m3.py report-rq5          # results/m3_rq5_dev.md, selection.json["m4_base"]

Chunking and pools come from results/m2/selection.json. The pool is the base retriever's top-100; rerankers
reorder its first N=50 (PLAN-M3 "Sabit kararlar"). Output: results/m3/rq5/{chunking}__{config}.{jsonl,summary.json}.
TRRAG_M3_OUT redirects all output for a smoke test; TRRAG_FAKE_RERANKER=1 replaces the cross-encoders with a
word-overlap scorer so the pipeline can be smoke-tested on CPU (with --base bm25-lemma).
"""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

import run_m2 as m2

from trrag.eval.run import evaluate, summarize
from trrag.eval.tokens import qwen_token_offsets
from trrag.experiment import pick_best
from trrag.retrieval.rerank import RERANKERS, config_name, rerank
from trrag.text import words

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("TRRAG_M3_OUT", ROOT / "results" / "m3"))
SMOKE = "TRRAG_M3_OUT" in os.environ
FAKE = os.environ.get("TRRAG_FAKE_RERANKER") == "1"
TOP_N = 50
E5 = "intfloat/multilingual-e5-large"
HYBRID = f"hybrid:bm25-lemma+{E5}"


class OverlapScorer:
    """CPU stand-in for smoke tests only: word overlap between query and text."""

    def score(self, pairs):
        return [len(set(words(q)) & set(words(t))) for q, t in pairs]


def m2_selection():
    return json.loads((m2.ROOT / "results" / "m2" / "selection.json").read_text(encoding="utf-8"))


def run(configs, limit):
    """configs: list of (pool retriever, reranker or None)."""
    docs, by_doc, dev = m2.load_dev()
    if limit:
        dev = dev[:limit]
    chunking = m2_selection()["rq1_chunking"]
    texts_by_doc = {d: doc.text for d, doc in docs.items()}
    spans = m2.chunk_corpus(chunking, docs, by_doc, m2.doc_offsets(docs))
    texts = [texts_by_doc[s.doc_id][s.start : s.end] for s in spans]
    tok = qwen_token_offsets()
    queries = {q.qid: q.text for q in dev}
    out_dir = OUT / "rq5"
    out_dir.mkdir(parents=True, exist_ok=True)
    memo = {}
    pools = {p: m2.rank(p, spans, texts, dev, memo)[0] for p in dict.fromkeys(p for p, _ in configs)}
    m2._ENCODERS.clear()  # free the embedder before loading cross-encoders
    print(f"[rq5 {chunking}] {len(spans):,} chunks; pools: {', '.join(pools)}", flush=True)
    for pool, reranker in configs:
        t0 = time.time()
        meta = {"pool": pool, "reranker": reranker, "top_n": TOP_N}
        rankings = pools[pool]
        if reranker is not None:
            if FAKE:
                scorer = OverlapScorer()
            else:
                from trrag.retrieval.rerank import make_reranker

                scorer = make_reranker(reranker, batch_size=32)
                pairs = [(queries[q], texts[i]) for q, r in rankings.items() for i in r[:TOP_N]]
                meta |= {"model": scorer.describe(), "n_pairs": len(pairs), "n_truncated": scorer.n_truncated(pairs)}
            t_score = time.time()
            rankings = rerank(rankings, queries, texts, scorer, TOP_N)
            meta["score_seconds"] = round(time.time() - t_score, 1)
            del scorer
        records = evaluate(dev, spans, rankings, texts_by_doc, tok)
        name = config_name(pool, reranker)
        jsonl_path, summary_path = m2.result_paths(out_dir, chunking, name)
        m2.guard_output(summary_path)
        with jsonl_path.open("w", encoding="utf-8", newline="\n") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary = summarize(records)
        seconds = round(time.time() - t0, 1)
        summary["meta"] = {"rq": "rq5", "chunking": chunking, "retriever": name, "seconds": seconds,
                           "limit": limit, "fake_reranker": FAKE, **meta}
        if meta.get("n_pairs"):  # scoring only; `seconds` also includes model load and evaluation
            summary["meta"]["pairs_per_second"] = round(meta["n_pairs"] / max(meta["score_seconds"], 1e-9), 1)
        summary_path.write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
        a = summary["ALL"]
        print(f"  {name:70s} hit@512 {a['hit']:6}  answer@512 {a['answer_in_context']}  ({seconds} s)", flush=True)
        try:
            import torch

            torch.cuda.empty_cache()
        except ImportError:
            pass


def load():
    summaries, records = m2.load_results("rq5", base=OUT) if not SMOKE else _load_smoke()
    if not SMOKE and (FAKE or any(s["meta"].get("fake_reranker") for s in summaries.values())):
        raise SystemExit("fake-reranker results are only allowed with TRRAG_M3_OUT (smoke tests)")
    return summaries, records


def _load_smoke():
    old = m2.SMOKE
    m2.SMOKE = True  # accept --limit runs
    try:
        return m2.load_results("rq5", base=OUT)
    finally:
        m2.SMOKE = old


def best_reranker(summaries, chunking, pool):
    names = [config_name(pool, r) for r in RERANKERS if (chunking, config_name(pool, r)) in summaries]
    best = pick_best({n: summaries[(chunking, n)] for n in names}, names, "hit")
    return summaries[(chunking, best)]["meta"]["reranker"]


def report(base):
    summaries, records = load()
    c = m2_selection()["rq1_chunking"]
    rows = [config_name(base, None), *(config_name(base, r) for r in RERANKERS)]
    hybrid_pool = HYBRID if base == E5 else f"hybrid:bm25-raw+{base}"
    rows.append(config_name(hybrid_pool, best_reranker(summaries, c, base)))  # stale hybrid rows are ignored
    rows = [r for r in dict.fromkeys(rows) if (c, r) in summaries]
    lines = m2.header("rq5", f"rerankers on `{c}` (top-{TOP_N} of the pool reordered)", summaries,
                      "hit@512; answer@512 also reported")
    lines[0] = lines[0].replace("# M2 RQ5", "# M3 RQ5")
    lines = [x.replace("(PLAN-M2)", "(PLAN-M3)") for x in lines]
    lines += m2.table([(c, r) for r in rows], summaries, "Chunking")
    lines += ["", "| Config | dtype | max length | pairs | truncated | pairs/s |", "|---|---|---|---|---|---|"]
    for r in rows:
        m = summaries[(c, r)]["meta"]
        if m.get("model"):
            lines.append(f"| {r} | {m['model']['dtype']} | {m['model']['max_length']} | {m['n_pairs']:,} "
                         f"| {m['n_truncated']} | {m.get('pairs_per_second')} |")
    ref = (c, config_name(base, None))
    for metric, label in (("hit", "hit@512"), ("answer_in_context", "answer@512")):
        lines += ["", f"## Paired {label} vs {base} without reranking", ""]
        lines += m2.paired_table(records, [((c, r), ref) for r in rows if (c, r) != ref], metric)
    choice = pick_best({r: summaries[(c, r)] for r in rows}, rows, "hit")
    lines += ["", f"**M4 base (highest hit@512 among: no reranking, {base} pool x rerankers, hybrid pool x best "
                  f"reranker; ties to the earlier one): `{choice}`**"]
    (OUT.parent / "m3_rq5_dev.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    if not SMOKE:
        path = m2.ROOT / "results" / "m2" / "selection.json"
        sel = json.loads(path.read_text(encoding="utf-8"))
        sel["m4_base"] = choice  # trrag.retrieval.rerank.parse_config(choice) -> (pool, reranker)
        sel["m4_base_params"] = {"top_n": TOP_N, "pool_k": m2.K, "rrf_k": 60}
        path.write_text(json.dumps(sel, indent=1) + "\n", encoding="utf-8", newline="\n")


def main():
    if FAKE and not SMOKE:
        raise SystemExit("TRRAG_FAKE_RERANKER=1 requires TRRAG_M3_OUT: fake scores must never reach results/m3")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rq5", "rq5-hybrid", "report-rq5"])
    ap.add_argument("--base", default=E5, help="pool retriever (default e5; bm25-lemma for CPU smoke tests)")
    ap.add_argument("--rerankers", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "rq5":
        rr = a.rerankers.split(",") if a.rerankers else list(RERANKERS)
        run([(a.base, None), *((a.base, r) for r in rr)], a.limit)
    elif a.cmd == "rq5-hybrid":
        summaries, _ = load()
        best = best_reranker(summaries, m2_selection()["rq1_chunking"], a.base)
        hybrid = HYBRID if a.base == E5 else f"hybrid:bm25-raw+{a.base}"  # smoke: a CPU-only hybrid
        run([(hybrid, best)], a.limit)
    else:
        report(a.base)


if __name__ == "__main__":
    main()

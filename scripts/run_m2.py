"""M2 runs on D1 dev (PLAN-M2 T6–T8).

  python scripts/run_m2.py rq1 [--chunkings a,b] [--retrievers ...] [--limit N]   # T6
  python scripts/run_m2.py report-rq1                                             # writes selection.json
  python scripts/run_m2.py rq2 [--limit N]                                        # T7, on the RQ1 chunking
  python scripts/run_m2.py report-rq2
  python scripts/run_m2.py rq3 [--limit N]                                        # T8, on the RQ1 chunking
  python scripts/run_m2.py rq3-hybrid                                             # selected sparse + RRF with best embedder
  python scripts/run_m2.py report-rq3

Per run: results/m2/{rq}/{chunking}__{retriever}.jsonl (one record per dev question) and .summary.json.
Dense retrievers need the WSL GPU env (scripts/setup_wsl.sh); BM25 and the random baselines run anywhere.
Retriever names: bm25-{raw,stem,lemma}, bge-m3 or a model id from trrag.retrieval.dense.MODELS,
random-doc, random-corpus, hybrid:A+B (RRF of A and B, k=60).
Only dev questions are ever loaded; assert_dev_only fails on anything else.
"""
import argparse
import json
import os
import pickle
import statistics
import time
from collections import defaultdict
from pathlib import Path

from trrag.data.corpus import load_ragturk
from trrag.data.split import split_questions
from trrag.eval.run import assert_dev_only, evaluate, summarize
from trrag.eval.stats import holm
from trrag.eval.testguard import assert_not_complete, assert_test_only, git_cmd, open_test_run
from trrag.eval.tokens import QWEN_TOKENIZER, qwen_token_offsets
from trrag.experiment import (
    CHUNKINGS,
    build_chunking,
    lexical_overlap,
    paired_compare,
    parse_hybrid,
    pick_best,
    pick_rq1,
    random_corpus,
    random_within_doc,
)
from trrag.retrieval.fusion import rrf

ROOT = Path(__file__).resolve().parent.parent
# TRRAG_M2_OUT redirects everything (runs, reports, selection) for an end-to-end smoke test; reports then
# accept --limit runs. The real results always live in results/m2.
OUT = Path(os.environ.get("TRRAG_M2_OUT", ROOT / "results" / "m2"))
SMOKE = "TRRAG_M2_OUT" in os.environ
CACHE = ROOT / "data" / "cache"
K = 100
SEED = 20261125
BASELINES = ["random-doc", "random-corpus"]
RQ1_RETRIEVERS = ["bm25-raw", "bge-m3"]
SPARSE = ["bm25-raw", "bm25-stem", "bm25-lemma"]
RQ2_RETRIEVERS = [*SPARSE, *(f"hybrid:{s}+bge-m3" for s in SPARSE)]
DENSE = [
    "bge-m3",
    "intfloat/multilingual-e5-large",
    "Qwen/Qwen3-Embedding-0.6B",
    "newmindai/Mursit-Large-TR-Retrieval",
    "trmteb/turkish-embedding-model",
]
MODEL_ALIASES = {"bge-m3": "BAAI/bge-m3"}


# ---------------------------------------------------------------- data


SPLIT = "dev"  # scripts/run_m5.py sets "test" (PLAN-M5 T2); the M2–M4 runners all load through load_dev()


def load_dev():
    """The questions of the current SPLIT: dev, except inside the M5 test run."""
    return load_split(SPLIT)


def guard_output(summary_path):
    """On the test split a finished run is never rerun or overwritten (PLAN-M5 T1)."""
    if SPLIT == "test":
        assert_not_complete(summary_path)


def load_split(name):
    """(docs, chunks by doc, questions of one split). The test split goes through the one-shot guard first
    (PLAN-M5 T1): TRRAG_TEST_RUN=1, a clean tree, the recorded commit and an unchanged plan."""
    if name not in ("dev", "test"):
        raise ValueError(f"unknown split {name!r}")
    if name == "test":
        ctx = ROOT / "data" / "cache" / "m4" / "contexts_full.jsonl"  # git-ignored, so pinned by hash
        open_test_run(ROOT / "results" / "m5" / "TEST_RUN.json", ROOT / "PLAN-M5.md", os.environ,
                      git=lambda *a: git_cmd("-C", str(ROOT), *a), inputs=[ctx, ctx.with_name(ctx.name + ".meta.json")])
    docs, chunks, questions = load_ragturk()
    raw = json.loads((ROOT / "data" / "splits" / "ragturk_wiki.json").read_text(encoding="utf-8"))
    split = {"dev": raw["dev"], "test": raw["test"]}  # the file also holds seed and counts
    qs = split_questions(questions, split)[name]
    (assert_dev_only if name == "dev" else assert_test_only)([q.qid for q in qs], split)
    by_doc = defaultdict(list)
    for c in chunks:
        by_doc[c.doc_id].append(c)
    return docs, by_doc, qs


def doc_offsets(docs):
    """Qwen3 token offsets of every document, cached (keyed by the tokenizer file and a hash of the corpus)."""
    import hashlib

    stat = QWEN_TOKENIZER.stat()
    corpus = hashlib.sha256("\x00".join(f"{d}\x01{doc.text}" for d, doc in sorted(docs.items())).encode()).hexdigest()
    path = CACHE / f"doc_offsets_{stat.st_size}_{int(stat.st_mtime)}_{corpus[:12]}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    tok = qwen_token_offsets()
    offs = {d: tok(doc.text) for d, doc in docs.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(offs))
    return offs


def chunk_corpus(name, docs, by_doc, offsets):
    spans = []
    for d in sorted(docs):
        spans += build_chunking(name, d, docs[d].text, offsets[d], by_doc[d])
    return spans


def selected_chunking():
    path = OUT / "selection.json"
    if not path.exists():
        raise SystemExit("run `report-rq1` first: RQ2/RQ3 use the chunking selected in RQ1")
    return json.loads(path.read_text(encoding="utf-8"))["rq1_chunking"]


# ---------------------------------------------------------------- retrieval

_ENCODERS = {}


def encoder(retriever):
    """One loaded encoder at a time (loading per chunking would waste time and VRAM)."""
    from trrag.retrieval.dense import SentenceTransformerEncoder

    model_id = MODEL_ALIASES.get(retriever, retriever)
    if model_id not in _ENCODERS:
        _ENCODERS.clear()
        _ENCODERS[model_id] = SentenceTransformerEncoder(model_id, batch_size=16)
    return _ENCODERS[model_id]


def rank(retriever, spans, texts, questions, memo):
    """Return (rankings, extra meta). `memo` holds this chunking's rankings so hybrids reuse their parts."""
    if retriever in memo:
        return memo[retriever]
    meta = {}
    parts = parse_hybrid(retriever)
    queries = [q.text for q in questions]
    if parts:
        ranked = [rank(p, spans, texts, questions, memo)[0] for p in parts]
        out = {q.qid: rrf([r[q.qid] for r in ranked], k=60)[:K] for q in questions}
    elif retriever == "random-doc":
        out = random_within_doc(spans, questions, SEED)
    elif retriever == "random-corpus":
        out = random_corpus(spans, questions, SEED, K)
    elif retriever.startswith("bm25-"):
        from trrag.retrieval.bm25 import BM25Index
        from trrag.text import make_analyzer

        t0 = time.time()
        index = BM25Index(texts, make_analyzer(retriever.removeprefix("bm25-")))
        meta = {"index_seconds": round(time.time() - t0, 1)}
        ids, _ = index.search(queries, K)
        out = {q.qid: [int(i) for i in row] for q, row in zip(questions, ids)}
    else:
        from trrag.retrieval.dense import DenseIndex

        enc = encoder(retriever)
        t0 = time.time()
        index = DenseIndex(enc, spans, texts, CACHE / "emb")
        meta = {"model": enc.describe(), "n_truncated": enc.n_truncated(texts),
                "index_seconds": round(time.time() - t0, 1)}
        ids, _ = index.search(queries, K)
        out = {q.qid: [int(i) for i in row] for q, row in zip(questions, ids)}
    memo[retriever] = (out, meta)
    return out, meta


def slug(retriever):
    return retriever.replace("/", "__").replace(":", "_").replace("+", "_and_")


def result_paths(out_dir, chunking, retriever):
    """(jsonl, summary) paths. Built by appending, never with_suffix: model ids contain dots (Qwen3-...-0.6B)."""
    stem = f"{chunking}__{slug(retriever)}"
    return out_dir / f"{stem}.jsonl", out_dir / f"{stem}.summary.json"


def run_grid(rq, chunkings, retrievers, limit):
    docs, by_doc, dev = load_dev()
    if limit:
        dev = dev[:limit]
    texts_by_doc = {d: doc.text for d, doc in docs.items()}
    offsets = doc_offsets(docs)
    tok = qwen_token_offsets()
    out_dir = OUT / rq
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in chunkings:
        spans = chunk_corpus(name, docs, by_doc, offsets)
        texts = [texts_by_doc[s.doc_id][s.start : s.end] for s in spans]
        print(f"[{rq} {name}] {len(spans):,} chunks", flush=True)
        memo = {}
        for retriever in retrievers:
            t0 = time.time()
            rankings, extra = rank(retriever, spans, texts, dev, memo)
            records = evaluate(dev, spans, rankings, texts_by_doc, tok)
            jsonl_path, summary_path = result_paths(out_dir, name, retriever)
            guard_output(summary_path)
            with jsonl_path.open("w", encoding="utf-8", newline="\n") as f:
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            summary = summarize(records)
            summary["meta"] = {
                "rq": rq, "chunking": name, "retriever": retriever, "n_chunks": len(spans),
                "seconds": round(time.time() - t0, 1),
                # every k-th chunk, so the sample spans the whole (doc-id sorted) corpus
                "mean_chunk_tokens": round(statistics.fmean(len(tok(t)) for t in texts[:: max(1, len(texts) // 5000)]), 1),
                "limit": limit,
                **extra,
            }
            summary_path.write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
            a = summary["ALL"]
            print(f"  {retriever:45s} hit@512 {a['hit']:6}  answer@512 {a['answer_in_context']}  "
                  f"({summary['meta']['seconds']} s)", flush=True)


# ---------------------------------------------------------------- reports


def load_results(rq, base=None):
    d = (base or OUT) / rq
    summaries, records = {}, {}
    for p in sorted(d.glob("*.summary.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        key = (s["meta"]["chunking"], s["meta"]["retriever"])
        summaries[key] = s
        records[key] = [json.loads(x) for x in p.with_name(p.name.replace(".summary.json", ".jsonl")).read_text(encoding="utf-8").splitlines()]
    if not SMOKE and any(s["meta"]["limit"] for s in summaries.values()):
        raise SystemExit(f"some {rq} runs used --limit; rerun them on the full dev set before reporting")
    return summaries, records


def table(rows, summaries, first_col):
    lines = [
        f"| {first_col} | Retriever | **hit@512** | answer@512 | answer, single occ. | hit FACT | hit INTERP | nDCG@10 | MRR | hit@1024 | answer@1024 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c, r in rows:
        if (c, r) not in summaries:
            continue
        s = summaries[(c, r)]
        a = s["ALL"]
        lines.append(
            f"| {c} | {r} | **{a['hit']}** | {a['answer_in_context']} | {a['answer_in_context_single']} | {s['FACTUAL']['hit']} "
            f"| {s['INTERPRETATION']['hit']} | {a['ndcg10']} | {a['mrr']} | {a['hit@1024']} | {a['answer@1024']} |"
        )
    return lines


def paired_table(records, pairs, metric):
    lines = [f"| Candidate | Reference | n | wins | losses | p | p (Holm) |", "|---|---|---|---|---|---|---|"]
    rows = [(a, b, paired_compare(records[a], records[b], metric)) for a, b in pairs if a in records and b in records]
    for (a, b, x), pa in zip(rows, holm([x["p"] for _, _, x in rows]) if rows else []):
        lines.append(f"| {a[0]} / {a[1]} | {b[0]} / {b[1]} | {x['n']} | {x['wins']} | {x['losses']} | {x['p']:.4f} | {pa:.4f} |")
    return lines


def header(rq, title, summaries, primary):
    any_s = next(iter(summaries.values()))["ALL"]
    return [
        f"# M2 {rq.upper()} (dev): {title}",
        "",
        f"Dev: {any_s['n']} questions; answer_in_context eligible: {any_s['n_answer']}. Primary budget 512 Qwen3 tokens.",
        f"Primary metric: {primary}. Dev numbers select a configuration; claims are made on test in M5.",
        "Paired tests are exact McNemar with Holm correction, reported as description only (PLAN-M2).",
        "",
    ]


def write(name, lines):
    (OUT.parent / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


def update_selection(**kv):
    path = OUT / "selection.json"
    sel = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    sel.update(kv)
    path.write_text(json.dumps(sel, indent=1) + "\n", encoding="utf-8", newline="\n")


def report_rq1():
    summaries, records = load_results("rq1")
    chunkings = [c for c in CHUNKINGS if all((c, r) in summaries for r in RQ1_RETRIEVERS)]
    choice = pick_rq1({k: v for k, v in summaries.items() if k[0] in chunkings and k[1] in RQ1_RETRIEVERS},
                      RQ1_RETRIEVERS)
    lines = header("rq1", "chunking", summaries, "answer@512 (design §4, rule (a)); hit@512 auxiliary, no veto")
    lines += [f"Chunk counts and mean tokens per chunk are in the .summary.json files.", ""]
    lines += table([(c, r) for c in CHUNKINGS for r in [*RQ1_RETRIEVERS, *BASELINES]], summaries, "Chunking")
    for r in RQ1_RETRIEVERS:
        lines += ["", f"## Paired answer@512 vs ragturk, {r}", ""]
        lines += paired_table(records, [((c, r), ("ragturk", r)) for c in chunkings if c != "ragturk"], "answer_in_context")
    lines += ["", f"**Selected chunking (mean answer@512 over {', '.join(RQ1_RETRIEVERS)}; ties by hit): `{choice}`**"]
    write("m2_rq1_dev.md", lines)
    update_selection(rq1_chunking=choice)


def overlap_split(dev, docs, records):
    """hit@512 for the low- and high-overlap halves of the questions (median split)."""
    ov = {q.qid: lexical_overlap(q.text, " ".join(docs[q.doc_id].text[g.start:g.end] for g in q.gold)) for q in dev}
    med = statistics.median(ov.values())
    out = {}
    for half, keep in (("low", lambda v: v <= med), ("high", lambda v: v > med)):
        rs = [r for r in records if keep(ov[r["qid"]])]
        out[half] = (len(rs), round(100 * statistics.fmean(r["hit"] for r in rs), 2))
    return med, out


def report_rq2():
    summaries, records = load_results("rq2")
    c = selected_chunking()
    sparse = [r for r in SPARSE if (c, r) in summaries]
    best = pick_best({r: summaries[(c, r)] for r in sparse}, sparse, "hit")
    lines = header("rq2", f"Turkish sparse retrieval on `{c}`", summaries, "hit@512")
    lines += table([(c, r) for r in [*RQ2_RETRIEVERS, *BASELINES]], summaries, "Chunking")
    lines += ["", "## Paired hit@512 vs bm25-raw", ""]
    lines += paired_table(records, [((c, r), (c, "bm25-raw")) for r in RQ2_RETRIEVERS if r != "bm25-raw"], "hit")
    docs, _, dev = load_dev()
    lines += ["", "## Lexical overlap (question vs gold, word Jaccard; median split; design §4 validity threat)", "",
              "| Retriever | low-overlap hit@512 (n) | high-overlap hit@512 (n) |", "|---|---|---|"]
    med = None
    for r in RQ2_RETRIEVERS:
        if (c, r) in records:
            med, o = overlap_split(dev, docs, records[(c, r)])
            lines.append(f"| {r} | {o['low'][1]} ({o['low'][0]}) | {o['high'][1]} ({o['high'][0]}) |")
    lines += ["", f"Median overlap: {med:.3f}." if med is not None else "", "",
              f"**Selected sparse retriever (highest hit@512; ties to the simpler one): `{best}`**"]
    write("m2_rq2_dev.md", lines)
    update_selection(rq2_sparse=best)


def report_rq3():
    summaries, records = load_results("rq3")
    c = selected_chunking()
    sel = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    dense = [r for r in DENSE if (c, r) in summaries]
    best = pick_best({r: summaries[(c, r)] for r in dense}, dense, "hit")
    final = f"hybrid:{sel['rq2_sparse']}+{best}"
    lines = header("rq3", f"embedding models on `{c}`", summaries, "hit@512")
    lines += table([(c, r) for r in [*DENSE, sel["rq2_sparse"], final]], summaries, "Chunking")
    lines += ["", "| Model | dtype | max tokens | truncated chunks | index seconds |", "|---|---|---|---|---|"]
    for r in dense:
        m = summaries[(c, r)]["meta"]
        lines.append(f"| {r} | {m['model']['dtype']} | {m['model']['max_seq_length']} | {m['n_truncated']} | {m['index_seconds']} |")
    lines += ["", "## Paired hit@512 vs bge-m3", ""]
    lines += paired_table(records, [((c, r), (c, "bge-m3")) for r in DENSE if r != "bge-m3"], "hit")
    for metric, label in (("hit", "hit@512"), ("answer_in_context", "answer@512")):
        lines += ["", f"## Paired {label}: final hybrid vs the selected embedder", ""]
        lines += paired_table(records, [((c, final), (c, best))], metric)
    cands = [x for x in (sel["rq2_sparse"], best, final) if (c, x) in summaries]
    base = pick_best({x: summaries[(c, x)] for x in cands}, cands, "hit")
    lines += ["", f"**Selected embedder: `{best}`. Final hybrid: `{final}`. M3 base (best of sparse / dense / hybrid "
              f"by hit@512): `{base}`**"]
    write("m2_rq3_dev.md", lines)
    update_selection(rq3_dense=best, m3_base=base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rq1", "report-rq1", "rq2", "report-rq2", "rq3", "rq3-hybrid", "report-rq3"])
    ap.add_argument("--chunkings", default=None)
    ap.add_argument("--retrievers", default=None)
    ap.add_argument("--limit", type=int, default=0, help="first N dev questions only (smoke test)")
    a = ap.parse_args()
    pick = lambda arg, default: arg.split(",") if arg else default  # noqa: E731
    if a.cmd == "rq1":
        run_grid("rq1", pick(a.chunkings, list(CHUNKINGS)), pick(a.retrievers, [*RQ1_RETRIEVERS, *BASELINES]), a.limit)
    elif a.cmd == "rq2":
        run_grid("rq2", [selected_chunking()], pick(a.retrievers, [*RQ2_RETRIEVERS, *BASELINES]), a.limit)
    elif a.cmd == "rq3":
        run_grid("rq3", [selected_chunking()], pick(a.retrievers, DENSE), a.limit)
    elif a.cmd == "rq3-hybrid":
        # After the dense runs: the selected sparse retriever, and its RRF with the best embedder.
        c = selected_chunking()
        sel = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
        summaries, _ = load_results("rq3")
        dense = [r for r in DENSE if (c, r) in summaries]
        best = pick_best({r: summaries[(c, r)] for r in dense}, dense, "hit")
        run_grid("rq3", [c], [sel["rq2_sparse"], f"hybrid:{sel['rq2_sparse']}+{best}"], 0)
    else:
        {"report-rq1": report_rq1, "report-rq2": report_rq2, "report-rq3": report_rq3}[a.cmd]()


if __name__ == "__main__":
    main()

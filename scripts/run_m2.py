"""M2 runs on D1 dev (PLAN-M2 T6–T8).

  python scripts/run_m2.py rq1 [--chunkings a,b] [--retrievers bm25-raw,bge-m3] [--limit N]
  python scripts/run_m2.py report-rq1

Per run: results/m2/rq1/{chunking}__{retriever}.jsonl (one record per dev question) and .summary.json.
Dense retrievers need the WSL GPU env (scripts/setup_wsl.sh); BM25 and the random baselines run anywhere.
Only dev questions are ever loaded; test qids make assert_dev_only fail.
"""
import argparse
import json
import pickle
import statistics
import time
from collections import defaultdict
from pathlib import Path

from trrag.data.corpus import load_ragturk
from trrag.data.split import split_questions
from trrag.eval.run import assert_dev_only, evaluate, summarize
from trrag.eval.stats import holm
from trrag.eval.tokens import QWEN_TOKENIZER, qwen_token_offsets
from trrag.experiment import CHUNKINGS, build_chunking, paired_compare, pick_rq1, random_corpus, random_within_doc

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "m2"
CACHE = ROOT / "data" / "cache"
K = 100
RQ1_RETRIEVERS = ["bm25-raw", "bge-m3"]
BASELINES = ["random-doc", "random-corpus"]
SEED = 20261125


def load_dev():
    docs, chunks, questions = load_ragturk()
    raw = json.loads((ROOT / "data" / "splits" / "ragturk_wiki.json").read_text(encoding="utf-8"))
    split = {"dev": raw["dev"], "test": raw["test"]}  # the file also holds seed and counts
    dev = split_questions(questions, split)["dev"]
    assert_dev_only([q.qid for q in dev], split)
    by_doc = defaultdict(list)
    for c in chunks:
        by_doc[c.doc_id].append(c)
    return docs, by_doc, dev


def doc_offsets(docs):
    """Qwen3 token offsets of every document, cached (keyed by the tokenizer file's size and mtime)."""
    stat = QWEN_TOKENIZER.stat()
    path = CACHE / f"doc_offsets_{stat.st_size}_{int(stat.st_mtime)}.pkl"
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


def rank(retriever, spans, texts, questions):
    queries = [q.text for q in questions]
    """Return (rankings, extra meta for the summary)."""
    meta = {}
    if retriever.startswith("bm25-"):
        from trrag.retrieval.bm25 import BM25Index
        from trrag.text import make_analyzer

        ids, _ = BM25Index(texts, make_analyzer(retriever.removeprefix("bm25-"))).search(queries, K)
    elif retriever == "random-doc":
        return random_within_doc(spans, questions, SEED), meta
    elif retriever == "random-corpus":
        return random_corpus(spans, questions, SEED, K), meta
    else:
        from trrag.retrieval.dense import DenseIndex

        enc = encoder(retriever)
        ids, _ = DenseIndex(enc, spans, texts, CACHE / "emb").search(queries, K)
        meta = {"model": enc.describe(), "n_truncated": enc.n_truncated(texts)}
    return {q.qid: [int(i) for i in row] for q, row in zip(questions, ids)}, meta


_ENCODERS = {}
MODEL_ALIASES = {"bge-m3": "BAAI/bge-m3"}


def encoder(retriever):
    """One loaded encoder per run (loading bge-m3 per chunking would waste ~20 s and VRAM)."""
    from trrag.retrieval.dense import SentenceTransformerEncoder

    model_id = MODEL_ALIASES.get(retriever, retriever)
    if model_id not in _ENCODERS:
        _ENCODERS.clear()  # keep at most one model on the GPU
        _ENCODERS[model_id] = SentenceTransformerEncoder(model_id, batch_size=16)
    return _ENCODERS[model_id]


def run_rq1(chunkings, retrievers, limit):
    docs, by_doc, dev = load_dev()
    if limit:
        dev = dev[:limit]
    texts_by_doc = {d: doc.text for d, doc in docs.items()}
    offsets = doc_offsets(docs)
    tok = qwen_token_offsets()
    out_dir = OUT / "rq1"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in chunkings:
        spans = chunk_corpus(name, docs, by_doc, offsets)
        texts = [texts_by_doc[s.doc_id][s.start : s.end] for s in spans]
        print(f"[{name}] {len(spans):,} chunks", flush=True)
        for retriever in retrievers:
            t0 = time.time()
            rankings, extra = rank(retriever, spans, texts, dev)
            records = evaluate(dev, spans, rankings, texts_by_doc, tok)
            stem = out_dir / f"{name}__{retriever}"
            with (stem.with_suffix(".jsonl")).open("w", encoding="utf-8", newline="\n") as f:
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            summary = summarize(records)
            summary["meta"] = {
                "chunking": name, "retriever": retriever, "n_chunks": len(spans), "seconds": round(time.time() - t0, 1),
                # every k-th chunk, so the sample spans the whole (doc-id sorted) corpus
                "mean_chunk_tokens": round(statistics.fmean(len(tok(t)) for t in texts[:: max(1, len(texts) // 5000)]), 1),
                "limit": limit,
                **extra,
            }
            stem.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
            a = summary["ALL"]
            print(f"  {retriever:14s} answer@512 {a['answer_in_context']}  hit@512 {a['hit']}  answer@1024 {a['answer@1024']}  "
                  f"({summary['meta']['seconds']} s)", flush=True)


def report_rq1():
    d = OUT / "rq1"
    summaries, records = {}, {}
    for p in sorted(d.glob("*.summary.json")):
        c, r = p.name.removesuffix(".summary.json").split("__")
        summaries[(c, r)] = json.loads(p.read_text(encoding="utf-8"))
        records[(c, r)] = [json.loads(line) for line in (d / f"{c}__{r}.jsonl").read_text(encoding="utf-8").splitlines()]
    if any(s["meta"]["limit"] for s in summaries.values()):
        raise SystemExit("some runs used --limit; rerun them on the full dev set before reporting")
    chunkings = [c for c in CHUNKINGS if all((c, r) in summaries for r in RQ1_RETRIEVERS)]
    complete = {k: v for k, v in summaries.items() if k[0] in chunkings and k[1] in RQ1_RETRIEVERS}
    choice = pick_rq1(complete, RQ1_RETRIEVERS)
    any_s = next(iter(summaries.values()))["ALL"]
    lines = [
        "# M2 RQ1 (dev): chunking",
        "",
        f"Dev: {any_s['n']} questions; answer_in_context eligible: {any_s['n_answer']}. Primary budget 512 Qwen3 tokens.",
        "Primary metric for RQ1: answer@512 (design §4, rule (a)); hit@512 is auxiliary, no veto. @1024 columns are secondary.",
        "Dev numbers select a configuration; claims are made on test in M5.",
        "",
        "| Chunking | Chunks | Tokens/chunk | Retriever | **answer@512** | answer, single occ. | hit ALL | hit FACT | hit INTERP | answer@1024 | hit@1024 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in CHUNKINGS:
        for r in [*RQ1_RETRIEVERS, *BASELINES]:
            if (c, r) not in summaries:
                continue
            s = summaries[(c, r)]
            lines.append(
                f"| {c} | {s['meta']['n_chunks']:,} | {s['meta']['mean_chunk_tokens']} | {r} | **{s['ALL']['answer_in_context']}** "
                f"| {s['ALL']['answer_in_context_single']} | {s['ALL']['hit']} | {s['FACTUAL']['hit']} | {s['INTERPRETATION']['hit']} "
                f"| {s['ALL']['answer@1024']} | {s['ALL']['hit@1024']} |"
            )
    lines += ["", "## Paired answer@512 vs ragturk (exact McNemar, Holm within retriever; descriptive)", "",
              "| Retriever | Chunking | n | wins | losses | p | p (Holm) |", "|---|---|---|---|---|---|---|"]
    for r in RQ1_RETRIEVERS:
        rows = [(c, paired_compare(records[(c, r)], records[("ragturk", r)], "answer_in_context"))
                for c in chunkings if c != "ragturk" and ("ragturk", r) in records]
        adj = holm([x["p"] for _, x in rows]) if rows else []
        for (c, x), pa in zip(rows, adj):
            lines.append(f"| {r} | {c} | {x['n']} | {x['wins']} | {x['losses']} | {x['p']:.4f} | {pa:.4f} |")
    lines += ["", f"**Selected chunking (rule: mean answer@512 over {', '.join(RQ1_RETRIEVERS)}; ties by hit): `{choice}`**", ""]
    (ROOT / "results" / "m2_rq1_dev.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    (OUT / "selection.json").write_text(json.dumps({"rq1_chunking": choice}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rq1", "report-rq1"])
    ap.add_argument("--chunkings", default=",".join(CHUNKINGS))
    ap.add_argument("--retrievers", default=",".join([*RQ1_RETRIEVERS, *BASELINES]))
    ap.add_argument("--limit", type=int, default=0, help="first N dev questions only (smoke test)")
    a = ap.parse_args()
    if a.cmd == "rq1":
        run_rq1(a.chunkings.split(","), a.retrievers.split(","), a.limit)
    else:
        report_rq1()


if __name__ == "__main__":
    main()

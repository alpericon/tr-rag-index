"""M4 runs on D1 dev: RQ4 contextual retrieval and late chunking (PLAN-M4 T3, T6, T7).

  python scripts/run_m4.py export-prompts --corpus gate|full|sub   # data/cache/m4/prompts_<corpus>.jsonl
  (WSL, ~/venvs/trrag-vllm) python scripts/gen_contexts.py <prompts> data/cache/m4/contexts_<corpus>.jsonl
  python scripts/run_m4.py cost            # results/m4/cost_gate.json: corpus decision by the PLAN-M4 rule
  python scripts/run_m4.py rq4-ctx         # bm25-lemma, e5, hybrid: plain vs contextual
  python scripts/run_m4.py rq4-late        # e5 and bge-m3: late vs naive span-mean (and the M2 encoders)
  python scripts/run_m4.py rq4-pipeline    # C0–C3 with the m4_base reranker
  python scripts/run_m4.py report-rq4      # results/m4_rq4_dev.md, selection.json["m5_config"]

Names: bm25-lemma, e5, bge-m3 (the M2 encoders); ctx-X (X over context + chunk); late-X / naive-mean-X
(transformers span-mean pooling, X in e5, bge-m3); hybrid:A+B (RRF k=60); POOL+rerank:R; POOL+rerank-ctx:R
(the reranker also sees the context). Metrics always use the original chunk spans: contexts live in the index only.
TRRAG_M4_OUT redirects output for a smoke test; with --limit the corpus is then cut to the limited questions'
documents plus 30 others. TRRAG_FAKE_CONTEXT=1 (smoke only) uses "this chunk is from <title>" as context.
"""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import run_m2 as m2

from trrag.contextual import (
    PROMPT_TEMPLATE,
    WINDOW_TOKENS,
    build_prompt,
    cache_key,
    contextual_texts,
    decide_corpus,
    doc_window,
    non_turkish,
    prompt_template_hash,
)
from trrag.eval.run import evaluate, summarize
from trrag.eval.tokens import qwen_token_offsets
from trrag.experiment import parse_hybrid, pick_best
from trrag.retrieval.fusion import rrf
from trrag.retrieval.rerank import config_name, parse_config, rerank

ROOT = m2.ROOT
OUT = Path(os.environ.get("TRRAG_M4_OUT", ROOT / "results" / "m4"))
SMOKE = "TRRAG_M4_OUT" in os.environ
FAKE = os.environ.get("TRRAG_FAKE_CONTEXT") == "1"
CACHE = m2.CACHE / "m4"
SEED = m2.SEED
ALIAS = {"e5": "intfloat/multilingual-e5-large", "bge-m3": "BAAI/bge-m3"}
GATE_DOCS, SUB_DOCS = 50, 1000
CTX_RUNS = ["bm25-lemma", "ctx-bm25-lemma", "e5", "ctx-e5", "hybrid:bm25-lemma+e5", "hybrid:ctx-bm25-lemma+ctx-e5"]
LATE_RUNS = ["e5", "naive-mean-e5", "late-e5", "bge-m3", "naive-mean-bge-m3", "late-bge-m3"]
DEV_LATE = "late-e5"  # best late dense on dev (results/m4_rq4_dev.md)


def selection():
    return json.loads((ROOT / "results" / "m2" / "selection.json").read_text(encoding="utf-8"))


def span_id(s):
    return f"{s.doc_id}:{s.start}:{s.end}"


# ---------------------------------------------------------------- corpus


def corpus_docs(all_docs, dev, mode, limit=0):
    """Document ids for a corpus mode: full, sub (dev docs + seeded others = 1000), gate (50 seeded docs)."""
    ids = sorted(all_docs)
    rng = random.Random(f"{SEED}:{mode}")
    if mode == "full":
        if SMOKE and limit:
            own = sorted({q.doc_id for q in dev})
            return sorted(own + rng.sample([d for d in ids if d not in set(own)], 30))
        return ids
    if mode == "gate":
        return sorted(rng.sample(ids, GATE_DOCS))
    if mode == "sub":
        own = sorted({q.doc_id for q in dev})
        return sorted(own + rng.sample([d for d in ids if d not in set(own)], SUB_DOCS - len(own)))
    raise ValueError(mode)


def corpus_mode():
    if SMOKE or m2.SPLIT == "test":  # PLAN-M5 decision 2: RQ4 on test uses the full corpus
        return "full"
    path = OUT / "cost_gate.json"
    if not path.exists():
        raise SystemExit("run the cost gate first (`cost`): it decides the corpus")
    mode = json.loads(path.read_text(encoding="utf-8"))["corpus"]
    if mode not in ("full", "sub"):
        raise SystemExit(f"cost gate decided {mode!r}: stop and ask (PLAN-M4)")
    return mode


def load(mode, limit=0):
    all_docs, by_doc, dev = m2.load_dev()
    if limit:
        dev = dev[:limit]
    offsets = m2.doc_offsets(all_docs)  # cached for the whole corpus
    keep = corpus_docs(all_docs, dev, mode, limit)
    docs = {d: all_docs[d] for d in keep}
    if mode != "gate":
        assert {q.doc_id for q in dev} <= set(docs), "every dev question's document must be in the corpus"
    chunking = selection()["rq1_chunking"]
    spans = m2.chunk_corpus(chunking, docs, by_doc, offsets)
    doc_texts = {d: doc.text for d, doc in docs.items()}
    texts = [doc_texts[s.doc_id][s.start : s.end] for s in spans]
    return dict(docs=docs, dev=dev, offsets=offsets, chunking=chunking, spans=spans, texts=texts,
                doc_texts=doc_texts, mode=mode)


# ---------------------------------------------------------------- contexts


def export_prompts(mode):
    c = load(mode)
    path = CACHE / f"prompts_{mode}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    n_window = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for s in c["spans"]:  # chunk_corpus orders by document, then position: prefix-cache friendly
            text = c["doc_texts"][s.doc_id]
            w = doc_window(text, c["offsets"][s.doc_id], s, WINDOW_TOKENS)
            n_window += w != (0, len(text))
            f.write(json.dumps({"id": span_id(s), "doc_id": s.doc_id, "prompt": build_prompt(text, s, w)},
                               ensure_ascii=False) + "\n")
    print(f"wrote {path}: {len(c['spans']):,} prompts from {len(c['docs']):,} documents; "
          f"{n_window} chunks see a {WINDOW_TOKENS}-token window instead of the whole document")


def load_contexts(c):
    if FAKE:
        return [f"Bu parça '{c['docs'][s.doc_id].title}' başlıklı belgeden." for s in c["spans"]]
    path = CACHE / f"contexts_{c['mode']}.jsonl"
    check_fingerprint(c["mode"])
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        rows[r["id"]] = r
    return [rows[span_id(s)]["context"] if span_id(s) in rows else None for s in c["spans"]]


def check_fingerprint(mode):
    """The contexts must come from the prompts file as it is now (M4 T5 review M1); returns the generation meta."""
    prompts = CACHE / f"prompts_{mode}.jsonl"
    meta = json.loads((CACHE / f"contexts_{mode}.jsonl.meta.json").read_text(encoding="utf-8"))
    if meta["fingerprint"]["prompts_sha256"] != hashlib.sha256(prompts.read_bytes()).hexdigest():
        raise SystemExit(f"contexts_{mode}.jsonl was generated from other prompts than {prompts.name}")
    return meta


def context_stats(c, contexts):
    """Written next to the runs: what was generated, its health and 20 seeded samples (PLAN-M4 "Kayıt")."""
    path = CACHE / f"contexts_{c['mode']}.jsonl"
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if not FAKE else []
    meta = None if FAKE else check_fingerprint(c["mode"])
    key = None
    if meta:  # model, revision, template, settings, spans and texts of the contexts in use
        f = meta["fingerprint"]
        key = cache_key(f["model"], f["revision"], PROMPT_TEMPLATE, {"window_tokens": WINDOW_TOKENS,
                        "max_new_tokens": f["max_new_tokens"]}, c["spans"], c["texts"])
    stats = {
        "file": str(path.relative_to(ROOT)) if not FAKE else "fake",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if not FAKE else None,
        "generation": meta,
        "prompt_template_sha256": prompt_template_hash(),
        "cache_key": key,
        "n": len(contexts),
        "finish_length": sum(r["finish_reason"] == "length" for r in rows),
        "empty": sum(not x.strip() for x in contexts),
        "non_turkish": sum(non_turkish(x) for x in contexts),
        "mean_chars": round(sum(len(x) for x in contexts) / len(contexts), 1),
    }
    rng = random.Random(f"{SEED}:samples")
    picks = sorted(rng.sample(range(len(contexts)), min(20, len(contexts))))
    lines = ["# M4 context samples (20, seeded)", ""]
    for k in picks:
        s = c["spans"][k]
        lines += [f"## {c['docs'][s.doc_id].title} ({span_id(s)})", "", "> " + c["texts"][k][:300].replace("\n", " ")
                  + ("…" if len(c["texts"][k]) > 300 else ""), "", "**Context:** " + contexts[k].strip(), ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "contexts.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "context_samples.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return stats


def cost():
    meta = check_fingerprint("gate")
    all_docs, by_doc, dev = m2.load_dev()
    chunking = selection()["rq1_chunking"]
    offsets = m2.doc_offsets(all_docs)
    n = {}
    for mode in ("gate", "full", "sub"):
        keep = corpus_docs(all_docs, dev, mode)
        n[mode] = len(m2.chunk_corpus(chunking, {d: all_docs[d] for d in keep}, by_doc, offsets))
    if meta["n_generated"] != n["gate"]:
        raise SystemExit(f"gate generated {meta['n_generated']} contexts, expected {n['gate']}")
    rate = meta["chunks_per_second"]
    hours = {m: round(n[m] / rate / 3600, 2) for m in ("full", "sub")}
    corpus = decide_corpus(hours["full"], hours["sub"])
    out = {"chunks": n, "chunks_per_second": rate, "estimated_hours": hours, "rule": "full <= 4 h, sub <= 12 h",
           "corpus": corpus, "generation": meta}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cost_gate.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- retrieval


class Ranker:
    """Rankings by name for one corpus; plain and contextual texts keep separate run_m2 memos."""

    def __init__(self, c, ctx_texts=None):
        self.c, self.ctx_texts = c, ctx_texts
        self.memo, self.memo_plain, self.memo_ctx = {}, {}, {}

    def __call__(self, name):
        if name in self.memo:
            return self.memo[name]
        c = self.c
        parts = parse_hybrid(name)
        if parts:
            ranked = [self(p)[0] for p in parts]
            out = {q.qid: rrf([r[q.qid] for r in ranked], k=60)[: m2.K] for q in c["dev"]}
            meta = {}
        elif name.startswith("ctx-"):
            if self.ctx_texts is None:
                raise SystemExit("contextual runs need the generated contexts")
            base = name.removeprefix("ctx-")
            out, meta = m2.rank(ALIAS.get(base, base), c["spans"], self.ctx_texts, c["dev"], self.memo_ctx)
        elif name.startswith(("late-", "naive-mean-")):
            out, meta = self._late(name)
        else:
            out, meta = m2.rank(ALIAS.get(name, name), c["spans"], c["texts"], c["dev"], self.memo_plain)
        self.memo[name] = (out, meta)
        return out, meta

    def _late(self, name):
        import torch

        from trrag.retrieval.dense import DenseIndex
        from trrag.retrieval.late import LateChunkingEncoder

        late = name.startswith("late-")
        base = name.removeprefix("late-").removeprefix("naive-mean-")
        m2._ENCODERS.clear()
        enc = LateChunkingEncoder(ALIAS[base], late=late)
        enc.bind(self.c["spans"], self.c["doc_texts"])
        t0 = time.time()
        index = DenseIndex(enc, self.c["spans"], self.c["texts"], m2.CACHE / "emb")
        meta = {"model": enc.describe(), "index_seconds": round(time.time() - t0, 1)}
        ids, _ = index.search([q.text for q in self.c["dev"]], m2.K)
        del enc, index
        torch.cuda.empty_cache()
        return {q.qid: [int(i) for i in row] for q, row in zip(self.c["dev"], ids)}, meta


def write_run(rq, c, name, rankings, meta, limit):
    tok = qwen_token_offsets()
    records = evaluate(c["dev"], c["spans"], rankings, c["doc_texts"], tok)
    out_dir = OUT / rq
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path, summary_path = m2.result_paths(out_dir, c["chunking"], name)
    m2.guard_output(summary_path)
    with jsonl_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = summarize(records)
    summary["meta"] = {"rq": rq, "chunking": c["chunking"], "retriever": name, "limit": limit, "corpus": c["mode"],
                       "n_docs": len(c["docs"]), "n_chunks": len(c["spans"]), "fake_context": FAKE, **meta}
    summary_path.write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    a = summary["ALL"]
    print(f"  {name:75s} hit@512 {a['hit']:6}  answer@512 {a['answer_in_context']}", flush=True)


def run_names(rq, names, limit, with_ctx):
    c = load(corpus_mode(), limit)
    ctx_texts = None
    if with_ctx:
        contexts = load_contexts(c)
        ctx_texts = contextual_texts(c["texts"], contexts)
        print("contexts:", json.dumps(context_stats(c, contexts)), flush=True)
    print(f"[{rq} {c['chunking']} {c['mode']}] {len(c['docs']):,} docs, {len(c['spans']):,} chunks", flush=True)
    ranker = Ranker(c, ctx_texts)
    for name in names:
        t0 = time.time()
        rankings, meta = ranker(name)
        write_run(rq, c, name, rankings, meta | {"seconds": round(time.time() - t0, 1)}, limit)
    return c, ranker


def best_late(summaries, chunking):
    names = [n for n in ("late-e5", "late-bge-m3") if (chunking, n) in summaries]
    if not names:
        raise SystemExit("run rq4-late first")
    return pick_best({n: summaries[(chunking, n)] for n in names}, names, "hit")


def pipeline_configs(late):
    pool0, reranker = parse_config(selection()["m4_base"])
    if pool0 != "hybrid:bm25-lemma+intfloat/multilingual-e5-large":
        raise SystemExit(f"unexpected m4_base pool {pool0}")
    pools = ["hybrid:bm25-lemma+e5", "hybrid:ctx-bm25-lemma+ctx-e5", f"hybrid:bm25-lemma+{late}",
             f"hybrid:ctx-bm25-lemma+{late}"]
    return [config_name(p, reranker) for p in pools], reranker


def late_choice(chunking=None):
    """The late dense of C2/C3: chosen on dev (M4); the test run reuses that choice (PLAN-M5)."""
    if m2.SPLIT == "test":
        return DEV_LATE
    summaries, _ = load_results("rq4-late")
    return best_late(summaries, chunking)


def run_pipeline(limit, skip=None):
    """C0–C3 and the +rerank-ctx variant; `skip(name)` drops runs already finished (M5 resume)."""
    c = load(corpus_mode(), limit)
    late = late_choice(c["chunking"])
    names, reranker = pipeline_configs(late)
    contexts = load_contexts(c)
    ctx_texts = contextual_texts(c["texts"], contexts)
    ranker = Ranker(c, ctx_texts)
    pools = {parse_config(n)[0]: ranker(parse_config(n)[0])[0] for n in names}
    m2._ENCODERS.clear()
    from trrag.retrieval.rerank import make_reranker

    scorer = make_reranker(reranker, batch_size=32)
    queries = {q.qid: q.text for q in c["dev"]}
    top_n = selection()["m4_base_params"]["top_n"]
    ctx_pool = "hybrid:ctx-bm25-lemma+ctx-e5"
    jobs = [(n, parse_config(n)[0], c["texts"]) for n in names]
    jobs.append((f"{ctx_pool}+rerank-ctx:{reranker}", ctx_pool, ctx_texts))  # reported, not a candidate
    jobs = [j for j in jobs if not (skip and skip(j[0]))]
    for name, pool, texts in jobs:
        t0 = time.time()
        rankings = rerank(pools[pool], queries, texts, scorer, top_n)
        meta = {"pool": pool, "reranker": reranker, "top_n": top_n, "model": scorer.describe(),
                "score_seconds": round(time.time() - t0, 1)}
        write_run("rq4-pipeline", c, name, rankings, meta, limit)


# ---------------------------------------------------------------- report


def load_results(rq):
    old = m2.SMOKE
    m2.SMOKE = SMOKE  # smoke reports accept --limit runs
    try:
        summaries, records = m2.load_results(rq, base=OUT)
    finally:
        m2.SMOKE = old
    if not SMOKE and any(s["meta"].get("fake_context") for s in summaries.values()):
        raise SystemExit("fake-context results are only allowed with TRRAG_M4_OUT (smoke tests)")
    return summaries, records


def m5_params(choice, base_params, mode, ctx_stats):
    """What M5 needs to rebuild `choice` on the test corpus: pool parts with full model ids (ctx: / late:
    prefixes kept), the context generator if a part is contextual, the late window if one is late
    (M4 T8 review L4). The selection corpus is recorded as information only."""
    pool = choice.split("+rerank")[0].removeprefix("hybrid:").split("+")

    def full(name):
        for tag in ("ctx-", "late-"):
            if name.startswith(tag) and name[len(tag):] in ALIAS:
                return f"{tag[:-1]}:{ALIAS[name[len(tag):]]}"
        return ALIAS.get(name, name)

    p = dict(base_params) | {"pool": [full(n) for n in pool], "selected_on_corpus": mode}
    if any(n.startswith("ctx-") for n in pool):
        fp = ctx_stats["generation"]["fingerprint"]
        p["context_generator"] = {k: fp[k] for k in ("model", "revision", "max_new_tokens", "temperature")} | {
            "prompt_template_sha256": ctx_stats["prompt_template_sha256"]}
    late = [n for n in pool if n.startswith("late-")]
    if late:
        p["late_window"] = {"e5": 512, "bge-m3": 8192}[late[0].removeprefix("late-")]
    return p


def report():
    s_ctx, r_ctx = load_results("rq4-ctx")
    s_late, r_late = load_results("rq4-late")
    s_pipe, r_pipe = load_results("rq4-pipeline")
    c = selection()["rq1_chunking"]
    late = best_late(s_late, c)
    names, _ = pipeline_configs(late)
    corpora = {(x["meta"]["corpus"], x["meta"]["n_chunks"]) for s in (s_ctx, s_late, s_pipe) for x in s.values()}
    if len(corpora) != 1:
        raise SystemExit(f"rq4 results come from different corpora: {sorted(corpora)}")  # M4 T5 review L1
    mode = corpora.pop()[0]
    gate = json.loads((OUT / "cost_gate.json").read_text(encoding="utf-8")) if (OUT / "cost_gate.json").exists() else {}
    ctx_stats = json.loads((OUT / "contexts.json").read_text(encoding="utf-8"))
    lines = m2.header("rq4", f"contextual retrieval and late chunking on `{c}`", s_pipe,
                      "hit@512; answer@512 also reported")
    lines[0] = lines[0].replace("# M2 RQ4", "# M4 RQ4")
    lines = [x.replace("(PLAN-M2)", "(PLAN-M4)") for x in lines]
    lines += [f"Corpus: **{mode}** (cost gate: {gate.get('estimated_hours')} h estimated at "
              f"{gate.get('chunks_per_second')} chunks/s). Contexts count only in the index, never in the budget.",
              f"Contexts: {ctx_stats['n']:,}; cut at the token limit {ctx_stats['finish_length']}; empty "
              f"{ctx_stats['empty']}; non-Turkish script {ctx_stats['non_turkish']}; mean {ctx_stats['mean_chars']} "
              "chars. Samples: `results/m4/context_samples.md`.", ""]
    lines += ["## Components without reranking", ""]
    lines += m2.table([(c, n) for n in CTX_RUNS], s_ctx, "Chunking")
    lines += m2.table([(c, n) for n in LATE_RUNS], s_late, "Chunking")[2:]
    comp_ctx = [("ctx-bm25-lemma", "bm25-lemma"), ("ctx-e5", "e5"),
                ("hybrid:ctx-bm25-lemma+ctx-e5", "hybrid:bm25-lemma+e5")]
    comp_late = [("late-e5", "e5"), ("late-e5", "naive-mean-e5"), ("late-bge-m3", "naive-mean-bge-m3"),
                 ("late-bge-m3", "bge-m3"), ("naive-mean-bge-m3", "bge-m3")]
    lines += ["", "| Config | index seconds | truncated / oversize |", "|---|---|---|"]
    for s in (s_ctx, s_late):
        for (_, n), x in s.items():
            m = x["meta"]
            trunc = m.get("n_truncated", (m.get("model") or {}).get("oversize_chunks"))
            lines.append(f"| {n} | {m.get('index_seconds')} | {trunc} |")
    for metric, label in (("hit", "hit@512"), ("answer_in_context", "answer@512")):
        lines += ["", f"### Paired {label}, components", ""]
        lines += m2.paired_table(r_ctx, [((c, a), (c, b)) for a, b in comp_ctx], metric)
        lines += m2.paired_table(r_late, [((c, a), (c, b)) for a, b in comp_late], metric)[2:]
    rows = [*names, next(n for _, n in s_pipe if "+rerank-ctx:" in n)]
    lines += ["", f"## Pipelines (best late dense by hit@512: `{late}`)", ""]
    lines += m2.table([(c, n) for n in rows], s_pipe, "Chunking")
    for metric, label in (("hit", "hit@512"), ("answer_in_context", "answer@512")):
        lines += ["", f"### Paired {label} vs C0 (`{names[0]}`)", ""]
        lines += m2.paired_table(r_pipe, [((c, n), (c, names[0])) for n in rows[1:]], metric)
    choice = pick_best({n: s_pipe[(c, n)] for n in names}, names, "hit")
    lines += ["", f"**M5 configuration (highest hit@512 among C0–C3; ties to the earlier one, C0 first): `{choice}`**"]
    (OUT.parent / "m4_rq4_dev.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    if not SMOKE:
        path = ROOT / "results" / "m2" / "selection.json"
        sel = json.loads(path.read_text(encoding="utf-8"))
        sel["m5_config"] = choice
        sel["m5_config_params"] = m5_params(choice, sel["m4_base_params"], mode, ctx_stats)
        path.write_text(json.dumps(sel, indent=1) + "\n", encoding="utf-8", newline="\n")


def main():
    if SMOKE and OUT.resolve() == (ROOT / "results" / "m4").resolve():
        raise SystemExit("TRRAG_M4_OUT must not point at results/m4")  # M4 T5 review L5
    if FAKE and not SMOKE:
        raise SystemExit("TRRAG_FAKE_CONTEXT=1 requires TRRAG_M4_OUT: fake contexts must never reach results/m4")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export-prompts", "cost", "rq4-ctx", "rq4-late", "rq4-pipeline", "report-rq4"])
    ap.add_argument("--corpus", choices=["gate", "full", "sub"], default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "export-prompts":
        export_prompts(a.corpus or corpus_mode())
    elif a.cmd == "cost":
        cost()
    elif a.cmd == "rq4-ctx":
        run_names("rq4-ctx", CTX_RUNS, a.limit, with_ctx=True)
    elif a.cmd == "rq4-late":
        run_names("rq4-late", LATE_RUNS, a.limit, with_ctx=False)
    elif a.cmd == "rq4-pipeline":
        run_pipeline(a.limit)
    else:
        report()


if __name__ == "__main__":
    main()

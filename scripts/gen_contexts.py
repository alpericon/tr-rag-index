"""Generate chunk contexts with vLLM (PLAN-M4 T3). Runs in ~/venvs/trrag-vllm and does not import trrag.

  python scripts/gen_contexts.py PROMPTS.jsonl OUT.jsonl [--model M --revision R] [--block 1024]

PROMPTS.jsonl: {"id", "doc_id", "prompt"} per chunk, grouped by document (written by run_m4.py export-prompts).
OUT.jsonl: {"id", "context", "finish_reason", "n_tokens"} per chunk; a rerun skips ids already written.
OUT.meta.json: the fingerprint (prompts sha256, model, revision, settings) a resume must match, one entry per
run, and totals (chunks, generation seconds, tokens, chunks/s) over all runs.
"""
import argparse
import json
import time
from pathlib import Path

MODELS = {  # PLAN-M4 "Yazmadan önce kontrol edilen gerçekler"
    "Qwen/Qwen3-4B-Instruct-2507-FP8": "8591804019c8b22094c3b5b4454e0edc05dffc98",
    "Qwen/Qwen3-4B-AWQ": "74d4bd2bd4bff9cafc9345221320bffb08b406a3",
    "Qwen/Qwen3-8B-AWQ": "4da05a8edb55c6046cce958586c33b61da07bb79",  # PLAN-M5 Phase 2 judge
}
MAX_NEW_TOKENS = 128  # M4 contexts; Phase 2 answers use 256 and the judge 8 (PLAN-M5)
MAX_MODEL_LEN = 8704  # 7680-token document window + chunk (<= 256) + instruction + chat template + output


def order_by_doc_length(rows):
    """Documents in ascending order of their longest prompt, each document's prompts kept together and in order.

    Mixing ~8k-token window prompts with short ones in one vLLM call filled the KV cache and made the scheduler
    preempt and recompute requests endlessly (M4 cost gate: 0.19 chunks/s, vs 2.99 and 0.86 for the short and long
    prompts run separately). Blocks of similar length avoid that; prefix sharing within a document is kept.
    """
    longest, first = {}, {}
    for k, r in enumerate(rows):
        longest[r["doc_id"]] = max(longest.get(r["doc_id"], 0), len(r["prompt"]))
        first.setdefault(r["doc_id"], k)
    return sorted(rows, key=lambda r: (longest[r["doc_id"]], first[r["doc_id"]]))


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts", type=Path)
    ap.add_argument("out", type=Path)
    # AWQ is the PLAN-M4 fallback, used because the FP8 weights (4.32 GiB) left 0.94 GiB of KV cache, less than
    # one 8704-token request (M4 T4 smoke).
    ap.add_argument("--model", default="Qwen/Qwen3-4B-AWQ", choices=list(MODELS))
    # Weights downloaded on the Windows side (snapshot of --model at its pinned revision): the hf_xet download
    # inside WSL crashed the WSL VM twice (M4 T4 smoke), so vLLM loads from this local copy instead.
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--block", type=int, default=1024)
    # the Windows display keeps ~1.1 GiB of the 8 GiB card, so vLLM's 0.9 default does not fit (M4 T4 smoke)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.84)
    ap.add_argument("--max-num-seqs", type=int, default=None, help="cap on concurrent requests (vLLM default)")
    ap.add_argument("--log-stats", action="store_true", help="vLLM throughput / KV cache / preemption logs")
    # Phase 2 (PLAN-M5): the same resumable, fingerprinted generation for answers and judge verdicts; the
    # output field is still called "context" and holds the generated text.
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    return ap.parse_args(argv)


def main():
    a = parse_args()

    import os

    # FlashInfer's sampler JIT-compiles with nvcc, which the WSL env does not have (M4 T4 smoke); greedy decoding
    # does not need it, vLLM's PyTorch sampler is used instead.
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    import hashlib

    rows = [json.loads(x) for x in a.prompts.read_text(encoding="utf-8").splitlines()]
    # Fingerprint of what produces the contexts: a resumed run must match it exactly (M4 T5 review M1).
    fingerprint = {"prompts_sha256": hashlib.sha256(a.prompts.read_bytes()).hexdigest(), "model": a.model,
                   "revision": MODELS[a.model], "max_new_tokens": a.max_new_tokens, "temperature": 0.0}
    meta_path = a.out.with_name(a.out.name + ".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    done = set()
    if a.out.exists():
        done = {json.loads(x)["id"] for x in a.out.read_text(encoding="utf-8").splitlines() if x.strip()}
    if done and (meta is None or meta["fingerprint"] != fingerprint):
        raise SystemExit(f"{a.out} was generated with other prompts or another model; refusing to mix them")
    if meta is None or not done:
        meta = {"fingerprint": fingerprint, "runs": []}
    todo = order_by_doc_length([r for r in rows if r["id"] not in done])
    print(f"{len(rows):,} prompts, {len(done):,} already done, {len(todo):,} to generate", flush=True)
    meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")

    t_load = time.time()
    source = {"model": a.model_path} if a.model_path else {"model": a.model, "revision": MODELS[a.model]}
    llm = LLM(**source, max_model_len=a.max_model_len, enable_prefix_caching=True,
              gpu_memory_utilization=a.gpu_memory_utilization, seed=0, disable_log_stats=not a.log_stats,
              **({"max_num_seqs": a.max_num_seqs} if a.max_num_seqs else {}))
    load_s = time.time() - t_load
    params = SamplingParams(temperature=0.0, max_tokens=a.max_new_tokens)
    chat_kwargs = {"enable_thinking": False}  # needed for the hybrid Qwen3-4B, a no-op for Instruct-2507
    t0, n_tok, n_len = time.time(), 0, 0
    with a.out.open("a", encoding="utf-8", newline="\n") as f:
        for b in range(0, len(todo), a.block):
            block = todo[b : b + a.block]
            outs = llm.chat([[{"role": "user", "content": r["prompt"]}] for r in block], params,
                            chat_template_kwargs=chat_kwargs, use_tqdm=False)
            for r, o in zip(block, outs, strict=True):
                c = o.outputs[0]
                n_tok += len(c.token_ids)
                n_len += c.finish_reason == "length"
                f.write(json.dumps({"id": r["id"], "context": c.text, "finish_reason": c.finish_reason,
                                    "n_tokens": len(c.token_ids)}, ensure_ascii=False) + "\n")
            f.flush()
            el = time.time() - t0
            print(f"  {b + len(block):,}/{len(todo):,}  {(b + len(block)) / el:.1f} chunks/s  {n_tok / el:.0f} tok/s",
                  flush=True)
    meta["runs"].append({
        "model_path": a.model_path, "vllm": vllm.__version__, "torch": torch.__version__,
        "max_model_len": a.max_model_len, "prefix_caching": True, "gpu_memory_utilization": a.gpu_memory_utilization,
        "max_num_seqs": a.max_num_seqs, "n_generated": len(todo), "load_seconds": round(load_s, 1), "seconds": round(time.time() - t0, 1),
        "generated_tokens": n_tok, "finish_length": n_len,
    })
    runs = meta["runs"]  # totals over every resumed run (generation time only, model load excluded)
    meta |= {k: sum(r[k] for r in runs) for k in ("n_generated", "seconds", "generated_tokens", "finish_length")}
    meta["chunks_per_second"] = round(meta["n_generated"] / max(meta["seconds"], 1e-9), 2)
    meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(meta))

if __name__ == "__main__":
    main()

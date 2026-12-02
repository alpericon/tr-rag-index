#!/usr/bin/env bash
# PLAN-M5 Phase 2 chain: prompts -> answers (Qwen3-4B-AWQ) -> judge prompts -> judge -> report.
# Usage (WSL, repo root): bash scripts/m5_phase2.sh dev 20      # smoke on dev questions (T5)
#                         TRRAG_TEST_RUN=1 bash scripts/m5_phase2.sh test 500   # T8, from the frozen commit
# Resumable: the generation steps skip ids already written (same prompts and model, else they refuse).
# JUDGE / JUDGE_PATH override the judge. Default is the PLAN-M5 fallback: Qwen3-8B-AWQ had no KV cache room in T5.
set -euo pipefail
cd "$(dirname "$0")/.."
SPLIT=${1:?dev or test}; N=${2:?number of questions}
P=~/venvs/trrag/bin/python
V=~/venvs/trrag-vllm/bin/python
if [ -n "${JUDGE:-}" ] && [ -z "${JUDGE_PATH:-}" ]; then echo "set JUDGE_PATH together with JUDGE" >&2; exit 2; fi
JUDGE=${JUDGE:-Qwen/Qwen3-4B-Instruct-2507-FP8}
JUDGE_PATH=${JUDGE_PATH:-/mnt/c/Users/alper/hf-models/Qwen3-4B-Instruct-2507-FP8}
if [ "$SPLIT" = test ]; then D=results/m5/phase2; else D=data/cache/m5/phase2-dev; fi
[ -f "$D/prompts.jsonl" ] || $P scripts/run_m5.py phase2-prompts --split "$SPLIT" --n "$N"
$V scripts/gen_contexts.py "$D/prompts.jsonl" "$D/answers.jsonl" --model-path /mnt/c/Users/alper/hf-models/Qwen3-4B-AWQ \
  --max-new-tokens 256 --max-model-len 4096 2>&1 | grep -E "prompts|chunks/s|^\{" | cut -c1-200
$P scripts/run_m5.py phase2-judge-prompts --split "$SPLIT"
$V scripts/gen_contexts.py "$D/judge_prompts.jsonl" "$D/judge.jsonl" --model "$JUDGE" --model-path "$JUDGE_PATH" \
  --max-new-tokens 8 --max-model-len 2048 2>&1 | grep -E "prompts|chunks/s|^\{|Error|error" | cut -c1-300
$P scripts/run_m5.py phase2-report --split "$SPLIT"
echo M5_PHASE2_DONE

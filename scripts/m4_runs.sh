#!/usr/bin/env bash
# PLAN-M4 T7: contexts for the corpus the cost gate chose, then the RQ4 runs and the report.
# Usage (WSL, repo root): bash scripts/m4_runs.sh   (resumable: gen_contexts skips contexts already written)
set -euo pipefail
cd "$(dirname "$0")/.."
P=~/venvs/trrag/bin/python
MODE=$($P -c "import json;print(json.load(open('results/m4/cost_gate.json'))['corpus'])")
$P scripts/run_m4.py export-prompts --corpus "$MODE"
~/venvs/trrag-vllm/bin/python scripts/gen_contexts.py "data/cache/m4/prompts_$MODE.jsonl" \
  "data/cache/m4/contexts_$MODE.jsonl" --model-path /mnt/c/Users/alper/hf-models/Qwen3-4B-AWQ \
  2>&1 | grep -E "prompts|chunks/s|^\{" | cut -c1-200
for cmd in rq4-ctx rq4-late rq4-pipeline report-rq4; do
  $P scripts/run_m4.py "$cmd" 2>&1 | grep -v -E "Batches|docs:|it/s"
done
echo M4_RUNS_DONE

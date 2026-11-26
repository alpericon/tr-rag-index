#!/usr/bin/env bash
# PLAN-M4 T6: generate contexts for the 50-document gate sample, then apply the cost-gate rule.
# Usage (WSL, repo root): bash scripts/m4_gate.sh
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL_PATH=/mnt/c/Users/alper/hf-models/Qwen3-4B-AWQ
~/venvs/trrag/bin/python scripts/run_m4.py export-prompts --corpus gate
~/venvs/trrag-vllm/bin/python scripts/gen_contexts.py data/cache/m4/prompts_gate.jsonl \
  data/cache/m4/contexts_gate.jsonl --model-path "$MODEL_PATH" --log-stats 2>&1 | grep -v -E "^\(EngineCore|^INFO|^WARNING|^DEBUG"
~/venvs/trrag/bin/python scripts/run_m4.py cost

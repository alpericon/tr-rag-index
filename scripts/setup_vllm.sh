#!/usr/bin/env bash
# Separate vLLM environment for context generation (PLAN-M4 T3). vLLM pins its own torch, so it never shares
# the trrag venv. gen_contexts.py runs here and does not import trrag.
# Usage (inside WSL, from the repo root): bash scripts/setup_vllm.sh
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

REPO="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$HOME/venvs/trrag-vllm"

uv venv --clear --python 3.12 "$VENV"
# Same version as the one already installed for another project, so uv should resolve from its cache.
uv pip install --python "$VENV/bin/python" "vllm==0.33.0"

"$VENV/bin/python" - <<'EOF'
import torch, vllm, transformers
print("vllm", vllm.__version__, "torch", torch.__version__, "transformers", transformers.__version__)
print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available in this venv; stopping")
EOF

uv pip freeze --python "$VENV/bin/python" > "$REPO/requirements-vllm.lock.txt"
echo "pinned versions written to requirements-vllm.lock.txt"

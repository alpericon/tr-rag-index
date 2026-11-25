#!/usr/bin/env bash
# Create the GPU retrieval environment inside WSL2 (PLAN-M2 T1).
# The venv lives on the WSL filesystem (fast I/O); the code stays on /mnt/c.
# Usage (inside WSL, from the repo root): bash scripts/setup_wsl.sh
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

REPO="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$HOME/venvs/trrag"

uv venv --clear --python 3.12 "$VENV"
# Pin torch/CUDA to the versions already in the uv cache (sql-rl); a fresh resolve downloads ~2.5 GB.
uv pip install --python "$VENV/bin/python" -c "$REPO/constraints-gpu.txt" -e "$REPO[gpu]" pytest

"$VENV/bin/python" - <<'EOF'
import importlib, torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available in this venv; stopping")
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), "GiB")
for m in ["sentence_transformers", "transformers", "bm25s", "Stemmer", "zeyrek", "numpy", "scipy"]:
    try:
        mod = importlib.import_module(m)
        print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "NOT AVAILABLE:", type(e).__name__, str(e)[:120])
EOF

uv pip freeze --python "$VENV/bin/python" > "$REPO/requirements-gpu.lock.txt"
echo "pinned versions written to requirements-gpu.lock.txt"
cd "$REPO" && "$VENV/bin/python" -m pytest -q

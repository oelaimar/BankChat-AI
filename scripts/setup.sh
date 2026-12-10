#!/usr/bin/env bash
# =============================================================================
# setup.sh - BankChat AI environment setup (same command for every teammate)
#
#   git clone <repo-url> && cd <repo>
#   bash scripts/setup.sh
#
# Optional:  HF_TOKEN=hf_xxx bash scripts/setup.sh   (logs in to Hugging Face)
#            bash scripts/setup.sh --with-vllm       (adds a separate .venv-vllm,
#                                                     versions chosen from the driver)
# =============================================================================
set -euo pipefail

# Always run from the repo root (this script lives in <repo>/scripts)
cd "$(dirname "$(readlink -f "$0")")/.."

WITH_VLLM=false
for arg in "$@"; do
  [ "$arg" = "--with-vllm" ] && WITH_VLLM=true
done

log() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }

if [ ! -f pyproject.toml ]; then
  echo "ERROR: pyproject.toml not found in $(pwd)."
  echo "Run this script from the cloned repo (git pull first), or ask the"
  echo "person who initialised the project to push pyproject.toml and uv.lock."
  exit 1
fi

# ---- 1. uv ------------------------------------------------------------------
log "1/4  uv"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv --version

# ---- 2. Python + dependencies ----------------------------------------------
log "2/4  Python 3.12 and dependencies"
uv python install 3.12
if [ -f uv.lock ]; then
  uv sync --frozen            # exact versions from uv.lock
else
  echo "WARNING: uv.lock missing - resolving versions (commit uv.lock afterwards)."
  uv sync
fi

# ---- 3. Checks ---------------------------------------------------------------
log "3/4  Checks"
uv run python - <<'EOF'
import torch
print("torch :", torch.__version__)
print("CUDA  :", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("GPU   :", p.name, f"{p.total_memory / 1e9:.1f} GB")
EOF

if [ -n "${HF_TOKEN:-}" ]; then
  uv run hf auth login --token "$HF_TOKEN" || echo "HF login failed (check token)."
else
  echo "HF_TOKEN not set. Later run:  uv run hf auth login"
fi

# ---- 4. vLLM (optional, separate environment) ------------------------------
if [ "$WITH_VLLM" = true ]; then
  log "4/4  vLLM in .venv-vllm (versions chosen from the driver)"
  bash scripts/install_vllm.sh
else
  log "4/4  vLLM skipped (use --with-vllm at deployment time)"
fi

printf '\nDone. Use:  uv run python -m src.training.train   |   bash scripts/launch_vllm.sh (after --with-vllm)\n'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

VENV=".venv-vllm"
MODEL_DIR="${1:-outputs/merged_model}"
PORT="${2:-8001}"
SERVED_NAME="bankchat"
MAX_MODEL_LEN=1024
GPU_MEM_UTIL=0.85

[ -x "${VENV}/bin/vllm" ] || { echo "ERREUR : ${VENV} absent. Lance d'abord : bash scripts/install_vllm.sh"; exit 1; }
[ -f "${MODEL_DIR}/config.json" ] || { echo "ERREUR : pas de modele dans ${MODEL_DIR} (config.json introuvable)."; exit 1; }

echo "Lancement de vLLM : ${MODEL_DIR} -> ${SERVED_NAME} sur le port ${PORT}"
export VLLM_USE_FLASHINFER_SAMPLER=0
exec "${VENV}/bin/vllm" serve "${MODEL_DIR}" \
  --served-model-name "${SERVED_NAME}" \
  --port "${PORT}" \
  --host 0.0.0.0 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --dtype bfloat16

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

VENV=".venv-vllm"
MODEL_DIR="${1:-outputs/merged_model}"
PORT="${2:-8001}"
SERVED_NAME="bankchat"
MAX_MODEL_LEN=1024
GPU_MEM_UTIL=0.85

LOG_DIR="outputs/logs"
LOG_FILE="${LOG_DIR}/vllm_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="${LOG_DIR}/vllm.pid"

[ -x "${VENV}/bin/vllm" ] || { echo "ERREUR : ${VENV} absent. Lance d'abord : bash scripts/install_vllm.sh"; exit 1; }
[ -f "${MODEL_DIR}/config.json" ] || { echo "ERREUR : pas de modele dans ${MODEL_DIR} (config.json introuvable)."; exit 1; }

mkdir -p "${LOG_DIR}"

echo "Lancement de vLLM : ${MODEL_DIR} -> ${SERVED_NAME} sur le port ${PORT}"
export VLLM_USE_FLASHINFER_SAMPLER=0
nohup "${VENV}/bin/vllm" serve "${MODEL_DIR}" \
  --served-model-name "${SERVED_NAME}" \
  --port "${PORT}" \
  --host 0.0.0.0 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --dtype bfloat16 \
  > "${LOG_FILE}" 2>&1 &

echo $! > "${PID_FILE}"
echo "vLLM lance en arriere-plan (PID $(cat "${PID_FILE}"))."
echo "Logs   : ${LOG_FILE}"
echo "Suivre : tail -f ${LOG_FILE}"
echo "Arreter: kill \$(cat ${PID_FILE})"

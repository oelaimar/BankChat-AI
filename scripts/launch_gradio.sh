#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

VENV=".venv"
PORT="${GRADIO_PORT:-7860}"

LOG_DIR="outputs/logs"
LOG_FILE="${LOG_DIR}/gradio_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="${LOG_DIR}/gradio.pid"

[ -x "${VENV}/bin/python" ] || { echo "ERREUR : ${VENV} absent. Lance d'abord : bash scripts/setup.sh"; exit 1; }

mkdir -p "${LOG_DIR}"

echo "Lancement de Gradio sur le port ${PORT} (endpoint vLLM : ${VLLM_BASE_URL:-http://localhost:8001/v1})"
nohup "${VENV}/bin/python" -m src.inference.gradio_app \
  > "${LOG_FILE}" 2>&1 < /dev/null &

echo $! > "${PID_FILE}"
echo "Gradio lance en arriere-plan (PID $(cat "${PID_FILE}"))."
echo "Logs   : ${LOG_FILE}"
echo "Suivre : tail -f ${LOG_FILE}"
echo "Arreter: kill \$(cat ${PID_FILE})"

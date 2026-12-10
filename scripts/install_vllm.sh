#!/usr/bin/env bash
# Installe vLLM dans un environnement SEPARE (.venv-vllm), avec la version de vLLM,
# la variante CUDA et le PyTorch fournis par vLLM choisis selon le driver de l'instance.
# A lancer depuis la racine du projet : bash scripts/install_vllm.sh
#
# Options : VLLM_VERSION=0.33.0 CUDA_VARIANT=cu130 bash scripts/install_vllm.sh   (forcer un choix)

set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
echo "install_vllm.sh : demarrage dans $(pwd)"

# Affiche la ligne en erreur au lieu de s'arreter en silence
trap 'echo "ERREUR : le script s est arrete a la ligne ${LINENO} (commande : ${BASH_COMMAND})" >&2' ERR

VENV=".venv-vllm"
PY_VERSION="3.12"

# Table de compatibilite (vLLM publie un wheel par variante CUDA) :
#   driver CUDA >= 13.0 -> vLLM 0.33.0 / cu130
#   driver CUDA >= 12.9 -> vLLM 0.32.0 / cu129 (derniere version avec les binaires CUDA 12.9)
VLLM_NEW="0.33.0"; VARIANT_NEW="cu130"
VLLM_OLD="0.32.0"; VARIANT_OLD="cu129"

export PATH="$HOME/.local/bin:$PATH"
command -v nvidia-smi >/dev/null || { echo "ERREUR : nvidia-smi introuvable (pas de GPU/driver ?)"; exit 1; }
command -v uv >/dev/null || { echo "ERREUR : uv introuvable. Lance d'abord : bash scripts/setup.sh"; exit 1; }

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 || true)
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 || true)
# sed au lieu de grep -P (non disponible partout)
DRIVER_CUDA=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n1 || true)
# Repli 1 : nvidia-smi -q
if [ -z "${DRIVER_CUDA}" ]; then
  DRIVER_CUDA=$(nvidia-smi -q 2>/dev/null | sed -n 's/^ *CUDA Version *: *\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n1 || true)
fi
# Repli 2 : demander au driver lui-meme (cuDriverGetVersion), sans dependre du format de nvidia-smi
if [ -z "${DRIVER_CUDA}" ]; then
  PYBIN="python3"; [ -x ".venv/bin/python" ] && PYBIN=".venv/bin/python"
  DRIVER_CUDA=$("${PYBIN}" - <<'PY' 2>/dev/null || true
import ctypes
try:
    lib = ctypes.CDLL("libcuda.so.1")
    v = ctypes.c_int()
    if lib.cuDriverGetVersion(ctypes.byref(v)) == 0:
        print(f"{v.value // 1000}.{(v.value % 1000) // 10}")
except Exception:
    pass
PY
)
fi

echo "GPU            : ${GPU_NAME:-inconnu} (compute capability ${CC:-inconnue})"
echo "Driver CUDA    : ${DRIVER_CUDA:-inconnu}"

[ -n "${DRIVER_CUDA}" ] || { echo "ERREUR : version CUDA du driver illisible (colle la sortie de nvidia-smi)."; exit 1; }
[ -n "${CC}" ] || { echo "ERREUR : compute capability illisible."; exit 1; }

# vLLM exige une compute capability >= 7.5 ; BF16 (--dtype bfloat16) exige >= 8.0
if ! awk -v c="${CC}" 'BEGIN{exit !(c>=8.0)}'; then
  echo "ERREUR : compute capability ${CC} < 8.0 (pas de BF16). Prends une GPU Ampere ou plus recente."
  exit 1
fi

ver_ge() { awk -v a="$1" -v b="$2" 'BEGIN{exit !(a+0>=b+0)}'; }

if [ -z "${VLLM_VERSION:-}" ] || [ -z "${CUDA_VARIANT:-}" ]; then
  if ver_ge "${DRIVER_CUDA}" 13.0; then
    VLLM_VERSION="${VLLM_NEW}"; CUDA_VARIANT="${VARIANT_NEW}"
  elif ver_ge "${DRIVER_CUDA}" 12.9; then
    VLLM_VERSION="${VLLM_OLD}"; CUDA_VARIANT="${VARIANT_OLD}"
  else
    echo "ERREUR : driver CUDA ${DRIVER_CUDA} trop ancien (il faut >= 12.9). Choisis une autre instance Vast.ai."
    exit 1
  fi
fi
echo "Choix          : vLLM ${VLLM_VERSION} / ${CUDA_VARIANT}"

# Rappel : l'env d'entrainement (torch cu132) demande un driver CUDA >= 13.2
if ! ver_ge "${DRIVER_CUDA}" 13.2; then
  echo "ATTENTION : ce driver (CUDA ${DRIVER_CUDA}) ne suffit pas pour l'env d'entrainement (torch cu132)."
  echo "            OK pour servir le modele, mais pas pour entrainer sur cette instance."
fi

uv python install "${PY_VERSION}"
rm -rf "${VENV}"
uv venv "${VENV}" --python "${PY_VERSION}"
uv pip install --python "${VENV}/bin/python" "vllm==${VLLM_VERSION}" \
  --extra-index-url "https://wheels.vllm.ai/${VLLM_VERSION}/${CUDA_VARIANT}" \
  --torch-backend="${CUDA_VARIANT}"

echo "Verification :"
"${VENV}/bin/python" - <<'PY'
import torch, vllm
print("  vllm   :", vllm.__version__)
print("  torch  :", torch.__version__, "(CUDA", torch.version.cuda + ")")
print("  GPU    :", torch.cuda.is_available())
raise SystemExit(0 if torch.cuda.is_available() else 1)
PY

mkdir -p outputs/logs
{
  echo "vllm=${VLLM_VERSION}"
  echo "variant=${CUDA_VARIANT}"
  "${VENV}/bin/python" -c "import torch; print('torch=' + torch.__version__)"
} > outputs/logs/vllm_versions.txt
echo "OK. Versions ecrites dans outputs/logs/vllm_versions.txt (a copier dans le README)."
echo "Lancer le serveur : bash scripts/launch_vllm.sh"

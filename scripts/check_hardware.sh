#!/usr/bin/env bash
# =============================================================================
# scripts/check_hardware.sh - GPU / VRAM / disk check for BankChat AI 
#
#   bash scripts/check_hardware.sh
#
# Thresholds (override with env vars):
#   MIN_VRAM_GB=24  MIN_DISK_GB=40  MIN_COMPUTE_CAP=8.0 (BF16 needs Ampere+)
# Writes a markdown report to outputs/logs/hardware_report.md
# Exit code: 0 = instance is sufficient, 1 = not sufficient.
# =============================================================================
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

MIN_VRAM_GB="${MIN_VRAM_GB:-24}"
MIN_DISK_GB="${MIN_DISK_GB:-40}"
MIN_COMPUTE_CAP="${MIN_COMPUTE_CAP:-8.0}"
REPORT="outputs/logs/hardware_report.md"
mkdir -p "$(dirname "$REPORT")"

FAIL=0
pass() { printf '  [PASS] %s\n' "$*"; }
fail() { printf '  [FAIL] %s\n' "$*"; FAIL=1; }

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found: this is not a GPU instance."
  exit 1
fi

IFS=',' read -r GPU_NAME VRAM_MIB DRIVER CAP < <(
  nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap \
             --format=csv,noheader,nounits | head -1
)
GPU_NAME="$(echo "$GPU_NAME" | xargs)"; DRIVER="$(echo "$DRIVER" | xargs)"
CAP="$(echo "$CAP" | xargs)"; VRAM_MIB="$(echo "$VRAM_MIB" | xargs)"
VRAM_GB=$(( VRAM_MIB / 1024 ))
DISK_GB="$(df -BG --output=avail . | tail -1 | tr -dc '0-9')"
CUDA_VER="$(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | awk '{print $3}')"
CPUS="$(nproc)"
RAM_GB="$(free -g | awk '/Mem:/ {print $2}')"

echo "Hardware check ($(date -u +%F))"
echo "  GPU    : $GPU_NAME (compute capability ${CAP:-unknown})"
echo "  VRAM   : ${VRAM_GB} GB"
echo "  Disk   : ${DISK_GB} GB free in $(pwd)"
echo "  Driver : $DRIVER (CUDA ${CUDA_VER:-?})"
echo "  CPU/RAM: $CPUS cores / ${RAM_GB} GB"
echo

[ "$VRAM_GB" -ge "$MIN_VRAM_GB" ] && pass "VRAM ${VRAM_GB} GB >= ${MIN_VRAM_GB} GB" \
                                   || fail "VRAM ${VRAM_GB} GB < ${MIN_VRAM_GB} GB"
[ "${DISK_GB:-0}" -ge "$MIN_DISK_GB" ] && pass "Disk ${DISK_GB} GB >= ${MIN_DISK_GB} GB" \
                                        || fail "Disk ${DISK_GB:-0} GB < ${MIN_DISK_GB} GB"
if [ -n "$CAP" ] && awk "BEGIN{exit !($CAP >= $MIN_COMPUTE_CAP)}"; then
  pass "Compute capability $CAP >= $MIN_COMPUTE_CAP (BF16 supported)"
else
  fail "Compute capability ${CAP:-unknown} < $MIN_COMPUTE_CAP (no BF16, build may not support this GPU)"
fi

# PyTorch sees the GPU? (only if the environment is already built)
if [ -d .venv ] && command -v uv >/dev/null 2>&1; then
  if uv run python -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    pass "PyTorch sees the GPU (torch.cuda.is_available() = True)"
  else
    fail "PyTorch cannot use the GPU (driver/CUDA mismatch or unsupported GPU)"
  fi
else
  echo "  [SKIP] PyTorch check (run scripts/setup.sh first)"
fi

VERDICT="SUFFICIENT for a 3B model with QLoRA"
[ "$FAIL" -ne 0 ] && VERDICT="NOT SUFFICIENT - rent a different instance"

cat > "$REPORT" <<EOF
## Hardware (Vast.ai)

- GPU: $GPU_NAME, ${VRAM_GB} GB VRAM (compute capability ${CAP:-unknown})
- Driver: $DRIVER (CUDA ${CUDA_VER:-?})
- Free disk: ${DISK_GB} GB
- CPU / RAM: $CPUS cores / ${RAM_GB} GB
- Checked on: $(date -u +%F)
- Verdict: $VERDICT
EOF

echo
echo "Verdict: $VERDICT"
echo "Report written to $REPORT (paste it into README.md)"
exit "$FAIL"

#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
if [[ -d /usr/lib/wsl/lib ]]; then
  export PATH="/usr/lib/wsl/lib:$PATH"
  export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
py="$HOME/NLP-Quantization-5090/.venv5090/bin/python"
[[ -x "$py" ]] || { echo "Missing V1 Python $py"; exit 2; }
case "${1:-}" in
  status) exec "$py" -B run.py status ;;
  tests|prepare|text|check|run|export) ;;
  *) echo 'W2E supports tests | prepare | text | check | run | export | status'; exit 2 ;;
esac
sha256sum --quiet -c SHA256SUMS
[[ ! -L work ]] || { echo 'Use a dedicated work directory'; exit 2; }
mkdir -p work
log=work/run-w2e.log
[[ "$1" != text ]] || log=work/text-w2e.log
if [[ "$1" != text ]]; then      # the text step only adds its own files, so it may run beside the GPU jobs
  exec 9>work/.writer.lock
  flock -n 9 || { echo 'A W2E process is already active'; exit 1; }
fi
{
  echo "=== $(date -Is) W2E $1 GPU $CUDA_VISIBLE_DEVICES ==="
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,memory.free,driver_version --format=csv || true
  fi
  if [[ "$1" == tests ]]; then
    CUDA_VISIBLE_DEVICES=-1 "$py" -B -m unittest -v test_w2e
  elif [[ "$1" == prepare || "$1" == text ]]; then
    CUDA_VISIBLE_DEVICES=-1 "$py" -B -u run.py "$1"
  else
    "$py" -B -u run.py "$1"
  fi
} 2>&1 | tee -a "$log"

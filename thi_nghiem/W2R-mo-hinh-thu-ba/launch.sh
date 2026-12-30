#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
# Without this PyTorch's cache outgrows the card on long prompts and WSL spills it to system memory. It needs many open files.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
ulimit -Sn "$(ulimit -Hn)"
if [[ -d /usr/lib/wsl/lib ]]; then
  export PATH="/usr/lib/wsl/lib:$PATH"
  export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
py="$HOME/NLP-Quantization-AR/venv/bin/python"
[[ -x "$py" ]] || { echo "Missing the AutoRound environment $py"; exit 2; }
case "${1:-}" in
  status) exec "$py" -B run.py status ;;
  tests|data|run|export) ;;
  *) echo 'W2R supports tests | data | run | export | status'; exit 2 ;;
esac
sha256sum --quiet -c SHA256SUMS
[[ ! -L work ]] || { echo 'Use a dedicated work directory'; exit 2; }
mkdir -p work
exec 9>work/.writer.lock
flock -n 9 || { echo 'A W2R process is already active'; exit 1; }
{
  echo "=== $(date -Is) W2R $1 GPU $CUDA_VISIBLE_DEVICES ==="
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,memory.free,driver_version --format=csv || true
  fi
  if [[ "$1" == tests ]]; then
    CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS="${W2R_THREADS:-8}" "$py" -B -m unittest -v test_w2r
  elif [[ "$1" == data ]]; then
    CUDA_VISIBLE_DEVICES=-1 "$py" -B -u run.py data
  else
    "$py" -B -u run.py "$1"
  fi
} 2>&1 | tee -a work/run-w2r.log

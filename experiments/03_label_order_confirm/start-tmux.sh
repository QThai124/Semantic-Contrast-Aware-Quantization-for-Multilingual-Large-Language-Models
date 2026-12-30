#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
stage="${1:-run}"
case "$stage" in check|run) ;; *) echo 'Use check or run'; exit 2 ;; esac
if tmux has-session -t '=nlpw2d' 2>/dev/null; then
  echo 'Already exists. Inspect with tmux attach -t nlpw2d'
  exit 1
fi
for other in nlpv6 nlpw2b nlpw2c; do
  if tmux has-session -t "=$other" 2>/dev/null; then
    echo "Session $other is open. Close it first, both need the same GPU."
    exit 1
  fi
done
tmux new-session -d -s nlpw2d -n "$stage" -c "$PWD" -e "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}" -e "W2D_STAGE=$stage" 'bash session.sh'
echo 'Started nlpw2d. Attach with tmux attach -t nlpw2d'

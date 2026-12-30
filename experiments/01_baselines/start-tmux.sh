#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
stage="${1:-run}"
case "$stage" in check|run) ;; *) echo 'Use check or run'; exit 2 ;; esac
if tmux has-session -t '=nlpw2b' 2>/dev/null; then
  echo 'Already exists. Inspect with tmux attach -t nlpw2b'
  exit 1
fi
if tmux has-session -t '=nlpv6' 2>/dev/null; then
  echo 'A V6 session is open. Close it first, both need the same GPU.'
  exit 1
fi
tmux new-session -d -s nlpw2b -n "$stage" -c "$PWD" -e "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}" -e "W2B_STAGE=$stage" 'bash session.sh'
echo 'Started nlpw2b. Attach with tmux attach -t nlpw2b'

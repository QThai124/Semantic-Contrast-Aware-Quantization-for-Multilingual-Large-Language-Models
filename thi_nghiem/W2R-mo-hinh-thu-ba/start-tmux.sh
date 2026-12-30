#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
stage="${1:-run}"
case "$stage" in run) ;; *) echo 'Use run'; exit 2 ;; esac
at=0
[[ -z "${2:-}" ]] || at="$(date -d "$2" +%s)"      # optional start time, for example "2026-12-30 01:00 UTC"
if tmux has-session -t '=nlpw2r' 2>/dev/null; then
  echo 'Already exists. Inspect with tmux attach -t nlpw2r'
  exit 1
fi
for other in nlpv6 nlpw2b nlpw2c nlpw2d nlpw2e nlpw2f nlpw2g nlpw2h nlpw2i nlpw2j nlpw2k nlpw2l nlpw2m nlpw2n nlpw2o nlpw2p nlpw2q nlpnoi nlptai; do
  if tmux has-session -t "=$other" 2>/dev/null; then
    echo "Session $other is open. Close it first, both need the same GPU."
    exit 1
  fi
done
tmux new-session -d -s nlpw2r -n "$stage" -c "$PWD" -e "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}" -e "W2R_STAGE=$stage" -e "W2R_AT=$at" 'bash session.sh'
echo 'Started nlpw2r. Attach with tmux attach -t nlpw2r'

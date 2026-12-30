#!/usr/bin/env bash
set -u
at="${W2R_AT:-0}"
if (( at > $(date +%s) )); then
  echo "Waiting until $(date -d "@$at")"
  while (( at > $(date +%s) )); do sleep 10; done
fi
bash launch.sh "${W2R_STAGE:-run}"
rc=$?
echo "W2R exit code $rc"
echo "Inspect with bash launch.sh status. Enter to close (auto close in 30s)."
read -rt 30 || true
exit "$rc"

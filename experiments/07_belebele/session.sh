#!/usr/bin/env bash
set -u
bash launch.sh "${W2H_STAGE:-run}"
rc=$?
echo "W2H exit code $rc"
echo "Inspect with bash launch.sh status. Enter to close (auto close in 30s)."
read -rt 30 || true
exit "$rc"

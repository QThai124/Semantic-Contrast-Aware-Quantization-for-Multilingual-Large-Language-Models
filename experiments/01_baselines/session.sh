#!/usr/bin/env bash
set -u
bash launch.sh "${W2B_STAGE:-run}"
rc=$?
echo "W2B exit code $rc"
echo "Inspect with bash launch.sh status. Enter to close (auto close in 30s)."
read -rt 30 || true
exit "$rc"

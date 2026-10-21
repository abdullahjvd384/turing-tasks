#!/bin/bash
# usage (inside WSL): bash grade_trial_v4.sh <trial_name>
# Grades a blind trial's estimator (C:/Users/abdul/inc_trials/<trial>/estimator) with the real verifier image
# on the final hidden line lists, exactly like a control (2 CPUs, 4096 MB, no network, Harbor reward precedence).
set -uo pipefail
T=/mnt/c/Users/abdul/inc_trials/$1
L=/tmp/trial_logs_$1; rm -rf "$L"; mkdir -p "$L"; chmod 777 "$L"
docker run --rm --network none --cpus 2 --memory 4096m --memory-swap 4096m -v "$T/estimator:/root/estimator:ro" \
  -v "$L:/logs/verifier" incubation-verifier:local bash /tests/test.sh 2>&1 | grep -E "^(FAILED|PASSED)|passed|failed" | tail -40
echo "official reward: $(cat $L/reward.json 2>/dev/null || cat $L/reward.txt 2>/dev/null)"

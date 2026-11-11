#!/bin/bash
# v1.0.1 (tests/ change only: exact CPU-limit enforcement): five verifier runs on the existing offline oracle
# artifact (stream A2) and stream B (controls incl. live alternatives, fault probes, isolation, regeneration).
set -u
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
export TASK=/mnt/c/Users/abdul/tt390027/tasks/task-390027
export EV=/mnt/c/Users/abdul/tt390027/dev/task-390027/evidence
export OUT=$EV/logs/final_v101
mkdir -p $OUT
ls -la $HOME/common390027-final/oracle_artifact/ || exit 1
sha256sum $HOME/common390027-final/oracle_artifact/estimate.py $TASK/solution/estimate.py
docker build -q -t common390027-verifier:local "$TASK/tests" || { echo BUILD FAILED; exit 1; }
bash $TASK/solution/evidence/final_validation.sh A2 > $OUT/streamA2.log 2>&1 &
sleep 30
bash $TASK/solution/evidence/final_validation.sh B > $OUT/streamB.log 2>&1 &
wait
echo "ALL STREAMS DONE $(date)"

#!/bin/bash
# Build both images once, then run validation streams A (oracle + five verifier runs) and B (controls, alternatives
# live, fault probes, isolation, regeneration) in parallel: two verifier streams (the 2-GB VM limit).
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-392869/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-392869
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
mkdir -p $EV/logs/final
cp $TASK/solution/evidence/final_validation.sh $EV/final_validation.sh
docker build -q -t followon392869-agent:local "$TASK/environment" && docker build -q -t followon392869-verifier:local "$TASK/tests" || { echo BUILD FAILED; exit 1; }
echo "images built $(date)"
bash $EV/final_validation.sh A > $EV/logs/final/streamA.log 2>&1 &
sleep 30
bash $EV/final_validation.sh B > $EV/logs/final/streamB.log 2>&1 &
wait
echo "ALL STREAMS DONE $(date)"

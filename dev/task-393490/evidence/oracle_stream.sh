#!/bin/bash
# Live reference run in the verifier image (oracle only).
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393490/solution/evidence
T=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393490
L=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393490/evidence/logs
for i in 1 2 3; do docker info >/dev/null 2>&1 && break; sleep 5; done
docker build -q -t mfpt-verifier:local "$T/tests" >/dev/null && echo BUILD_OK
export CONTROLS_TMP=/tmp
SKIP_BUILD=1 CONTROLS_OUT=control_results_a.json python3 "$EV/run_controls.py" "$T" oracle > "$L/controls_a_v2.log" 2>&1
echo ORACLE_DONE

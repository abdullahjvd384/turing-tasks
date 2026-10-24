#!/bin/bash
# Live reference run in the verifier image (after the local profile fits, for a clean timing).
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393545/solution/evidence
T=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393545
L=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393545/evidence/logs
mkdir -p "$L"
for i in 1 2 3; do docker info >/dev/null 2>&1 && break; sleep 5; done
export CONTROLS_TMP=/tmp
SKIP_BUILD=1 CONTROLS_OUT=control_results_a.json python3 "$EV/run_controls.py" "$T" oracle > "$L/controls_a.log" 2>&1
echo ORACLE_DONE

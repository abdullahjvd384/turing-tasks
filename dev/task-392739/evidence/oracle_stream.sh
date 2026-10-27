#!/bin/bash
# Build the verifier image and grade the reference program LIVE in it (exactly like a submission): stream A.
set -u
T=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-392739
L=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-392739/evidence/logs
mkdir -p "$L"
for i in 1 2 3; do docker info >/dev/null 2>&1 && break; sleep 10; done
docker info >/dev/null 2>&1 || { echo DOCKER_DOWN; exit 1; }
docker build -q -t cohort-verifier:local "$T/tests" >/dev/null && echo BUILD_OK || { echo BUILD_FAILED; exit 1; }
CONTROLS_TMP=/tmp SKIP_BUILD=1 CONTROLS_OUT=control_results_a.json python3 "$T/solution/evidence/run_controls.py" "$T" oracle > "$L/docker_oracle.log" 2>&1
echo ORACLE_DONE

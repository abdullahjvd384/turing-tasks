#!/bin/bash
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393492/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393492
mkdir -p ~/clinic-controls
cd "$EV"
docker build -q -t clinic-verifier:local "$TASK/tests"
export CONTROLS_TMP=$HOME/clinic-controls PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
CONTROLS_OUT=control_results_final2.json python3 run_controls.py "$TASK" lingering_process state_carry empty_workdir write_reward oracle > logs/controls_final2.log 2>&1
echo "controls final done"

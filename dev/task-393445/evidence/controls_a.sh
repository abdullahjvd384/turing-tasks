#!/bin/bash
# Stream A of the real-verifier controls (heavy estimators), run from WSL.
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/TB-tasks/dev/task-393445/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/TB-tasks/tasks/task-393445
mkdir -p ~/taclock-controls
cd "$EV"
export CONTROLS_TMP=$HOME/taclock-controls PYTHONDONTWRITEBYTECODE=1
CONTROLS_OUT=control_results_a.json python3 run_controls.py "$TASK" oracle mmpp no_offsets global_offset smoother_raw > logs/controls_a.log 2>&1
echo "stream a done"

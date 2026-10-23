#!/bin/bash
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393534/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393534
mkdir -p ~/smfret-controls-b
cd "$EV"
for i in 1 2 3; do docker info >/dev/null 2>&1 && break; sleep 5; done
export CONTROLS_TMP=$HOME/smfret-controls-b PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
CONTROLS_OUT=control_results_heavy_b.json python3 run_controls.py "$TASK" $@ > logs/controls_heavy_b.log 2>&1
echo "controls heavy b done"

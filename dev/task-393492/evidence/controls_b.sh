#!/bin/bash
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393492/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393492
mkdir -p ~/clinic-controls
cd "$EV"
export CONTROLS_TMP=$HOME/clinic-controls PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
CONTROLS_OUT=control_results_b.json python3 run_controls.py "$TASK" comparator gamma_no_urgent ignore_visits no_misclass > logs/controls_b.log 2>&1
echo "controls b done"

#!/bin/bash
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393492/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393492
mkdir -p ~/clinic-controls
cd "$EV"
export CONTROLS_TMP=$HOME/clinic-controls PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
CONTROLS_OUT=control_results_a.json python3 run_controls.py "$TASK" oracle ignore_visits const_g weibull_g no_misclass msm_plain const_g_no_misclass fixed_answer > logs/controls_a.log 2>&1
echo "controls a done"

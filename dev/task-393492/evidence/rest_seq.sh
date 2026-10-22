#!/bin/bash
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393492/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393492
cd "$EV"
bash $EV/harbor.sh > $EV/logs/harbor_final.log 2>&1
echo "harbor done" >> logs/rest_seq.log
mkdir -p ~/clinic-controls
export CONTROLS_TMP=$HOME/clinic-controls PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
CONTROLS_OUT=control_results_c.json python3 run_controls.py "$TASK" homog fixed_answer gamma_no_urgent ignore_visits no_misclass > logs/controls_c.log 2>&1
echo "rest seq done" >> logs/rest_seq.log

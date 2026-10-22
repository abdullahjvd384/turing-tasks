#!/bin/bash
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393492/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393492
cd "$EV"; mkdir -p ~/clinic-controls
export CONTROLS_TMP=$HOME/clinic-controls PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
CONTROLS_OUT=control_results_c.json python3 run_controls.py "$TASK" homog fixed_answer gamma_no_urgent > logs/controls_c.log 2>&1 &
CONTROLS_OUT=control_results_d.json python3 run_controls.py "$TASK" no_misclass ignore_visits > logs/controls_d.log 2>&1 &
wait
echo "streams cd done" >> logs/rest_seq.log

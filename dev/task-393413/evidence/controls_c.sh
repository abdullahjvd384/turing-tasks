#!/bin/bash
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393413/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393413
cd "$EV"; export CONTROLS_TMP=$HOME/tsalert-controls PYTHONDONTWRITEBYTECODE=1
CONTROLS_OUT=control_results_c.json python3 run_controls.py "$TASK" mmpp > logs/controls_c.log 2>&1
echo "stream c done"

#!/bin/bash
cd /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393413/evidence; export CONTROLS_TMP=$HOME/tsalert-controls PYTHONDONTWRITEBYTECODE=1
CONTROLS_OUT=control_results_d.json python3 run_controls.py /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393413 fixed_labels > logs/controls_d.log 2>&1

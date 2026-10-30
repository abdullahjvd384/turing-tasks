#!/bin/bash
# Re-run of stream B's control step (the first attempt hit a syntax error in run_controls.py).
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393448/evidence
cd "$EV"
export CONTROLS_TMP=$HOME/bpalarm-controls PYTHONDONTWRITEBYTECODE=1 CONTROLS_OUT=control_results_v11.json SKIP_BUILD=1
mkdir -p "$CONTROLS_TMP"
python3 run_controls.py /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393448 "$@" 2>&1 | tee -a logs/v11/controls_v11.log
echo "CONTROLS DONE"

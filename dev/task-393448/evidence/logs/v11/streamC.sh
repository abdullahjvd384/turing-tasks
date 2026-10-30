#!/bin/bash
# Third stream (2026-10-30): the last four crux controls of stream B, taken from the end of its list.
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393448/evidence
cd "$EV"
export CONTROLS_TMP=$HOME/bpalarm-controls-c PYTHONDONTWRITEBYTECODE=1 CONTROLS_OUT=control_results_v11c.json SKIP_BUILD=1
mkdir -p "$CONTROLS_TMP"
python3 run_controls.py /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393448 smoother_1p5min smoother_1min ignore_lockout mask_session 2>&1
echo "STREAM C DONE"

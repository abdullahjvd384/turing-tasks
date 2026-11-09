#!/bin/bash
# Grade controls with the real verifier image inside WSL. usage: bash wsl_controls.sh <control> [...]
export REPO=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks
export CONTROLS_TMP=$HOME/bars404499-controls PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
mkdir -p "$CONTROLS_TMP"
cd "$REPO/dev/task-404499" && python3 run_controls.py "$REPO/tasks/task-404499" "$@"

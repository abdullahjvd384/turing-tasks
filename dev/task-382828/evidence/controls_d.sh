#!/bin/bash
# usage: bash controls.sh [control ...]   (runs inside WSL Ubuntu-24.04)
set -uo pipefail
docker info > /dev/null 2>&1 || docker info > /dev/null 2>&1 || true
REPO=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks
cd "$REPO/dev/task-382828/evidence"
PYTHONDONTWRITEBYTECODE=1 CTRL_OUT=control_results_c.json python3 -u plantlat_grade.py "$REPO/tasks/task-382828" "$@" 2>&1

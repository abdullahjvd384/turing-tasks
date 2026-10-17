#!/bin/bash
# usage: bash controls.sh [control ...]   (runs inside WSL Ubuntu-24.04)
set -uo pipefail
docker info > /dev/null 2>&1 || docker info > /dev/null 2>&1 || true
REPO=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks
cd "$REPO/dev/task-392870/evidence"
PYTHONDONTWRITEBYTECODE=1 python3 -u run_controls.py "$REPO/tasks/task-392870" "$@" 2>&1

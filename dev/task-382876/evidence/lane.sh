#!/bin/bash
# usage: CTRL_OUT=<file> bash lane.sh control ...   (inside WSL Ubuntu-24.04; one lane of real-verifier controls)
set -uo pipefail
REPO=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks
cd "$REPO/dev/task-382876/evidence"
docker info > /dev/null 2>&1 || docker info > /dev/null 2>&1 || true
PYTHONDONTWRITEBYTECODE=1 python3 -u run_controls.py "$REPO/tasks/task-382876" "$@" 2>&1

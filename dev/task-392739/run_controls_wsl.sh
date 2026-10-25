#!/bin/bash
# usage: run_controls_wsl.sh <output json name> <control> [control ...]   (runs inside WSL Ubuntu)
set -u
T=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-392739
OUT=$1; shift
cd "$T/solution/evidence"
SKIP_BUILD=1 CONTROLS_OUT="$OUT" python3 -u run_controls.py "$T" "$@" 2>&1

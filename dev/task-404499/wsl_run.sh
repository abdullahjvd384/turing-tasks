#!/bin/bash
# Run a stage of final_validation.sh inside WSL Ubuntu-24.04 (Docker there). usage: bash wsl_run.sh <stage> [args]
export REPO=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks
cd "$HOME" || exit 1
bash "$REPO/dev/task-404499/final_validation.sh" "$@"

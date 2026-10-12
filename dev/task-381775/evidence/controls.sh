#!/bin/bash
# Grade controls with the real verifier image. usage: bash controls.sh [control ...]   (inside WSL Ubuntu-24.04)
set -uo pipefail
docker info > /dev/null 2>&1 || docker info > /dev/null 2>&1 || true
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$REPO/dev/task-381775/evidence"
# staging area on the Linux file system (symlink control, permissions) and outside cleaned temp dirs
export CONTROLS_TMP=~/ps-controls-tmp
mkdir -p "$CONTROLS_TMP"
PYTHONDONTWRITEBYTECODE=1 python3 -u run_controls.py "$REPO/tasks/task-381775" "$@" 2>&1

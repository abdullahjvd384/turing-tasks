#!/bin/bash
# usage: bash controls.sh [control ...]   (runs inside WSL Ubuntu-24.04)
set -uo pipefail
docker info > /dev/null 2>&1 || docker info > /dev/null 2>&1 || true
REPO=$(cd "$(dirname "$(readlink -f "$0")")/../../.." && pwd)   # repo root on any machine
cd "$REPO/dev/task-390027/evidence"
PYTHONDONTWRITEBYTECODE=1 python3 -u run_controls.py "$REPO/tasks/task-390027" "$@" 2>&1

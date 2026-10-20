#!/bin/bash
# usage: bash controls_v3.sh <out.json> [control ...]   (runs inside WSL Ubuntu-24.04)
set -uo pipefail
docker info > /dev/null 2>&1 || docker info > /dev/null 2>&1 || true
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$REPO/dev/task-392871/v3"
OUT=$1; shift
CTRL_OUT=$OUT PYTHONDONTWRITEBYTECODE=1 python3 -u run_controls_v3.py "$REPO/tasks/task-392871" "$@" 2>&1

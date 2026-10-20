#!/bin/bash
# usage: bash isolation.sh   (runs inside WSL Ubuntu-24.04): builds the verifier image and runs the exit-path check
set -uo pipefail
docker info > /dev/null 2>&1 || docker info > /dev/null 2>&1 || docker info > /dev/null 2>&1
REPO=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks
docker build -q -t spoilage-verifier:local "$REPO/tasks/task-382838/tests" 2>&1 | tail -3
docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 -v "$REPO/dev/task-382838/evidence:/check:ro" \
    spoilage-verifier:local python3 /check/isolation_check.py 2>&1 | tee "$REPO/dev/task-382838/evidence/logs/isolation_check.log"

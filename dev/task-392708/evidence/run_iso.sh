#!/bin/bash
# WSL: rebuild the verifier image and run the exit-path / resource-limit isolation check
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-392708
docker build -q -t sel392708-verifier:local "$TASK/tests" || exit 1
t0=$(date +%s)
docker run --rm --network none -v "$TASK/solution/evidence:/check:ro" sel392708-verifier:local python3 /check/isolation_check.py
echo "isolation exit $? $(( $(date +%s) - t0 )) s"

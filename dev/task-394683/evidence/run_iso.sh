#!/bin/bash
# WSL: rebuild the verifier image and run the exit-path / resource-limit isolation check
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-394683
OUT=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-394683/evidence/logs/final
docker build -q -t split394683-verifier:local "$TASK/tests" || exit 1
t0=$(date +%s)
docker run --rm --network none -v "$TASK/solution/evidence:/check:ro" split394683-verifier:local python3 /check/isolation_check.py > "$OUT/isolation_check.log" 2>&1
echo "isolation exit $? $(( $(date +%s) - t0 )) s"; cat "$OUT/isolation_check.log"

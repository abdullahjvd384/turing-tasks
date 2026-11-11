#!/bin/bash
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-390027
OUT=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-390027/evidence/logs/final
docker run --rm --network none -v "$TASK/solution/evidence:/check:ro" common390027-verifier:local python3 /check/isolation_check.py > "$OUT/isolation_check_alone.log" 2>&1
echo "isolation exit $?"; grep -E "cpu_|SOME|ALL" "$OUT/isolation_check_alone.log"

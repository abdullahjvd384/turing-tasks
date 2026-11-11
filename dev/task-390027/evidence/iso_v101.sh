#!/bin/bash
# v1.0.1: rebuild the verifier image from the fix worktree and run the exit-path isolation check alone.
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
TASK=${TASK:-/mnt/c/Users/abdul/tt390027/tasks/task-390027}
OUT=${OUT:-/mnt/c/Users/abdul/tt390027/dev/task-390027/evidence/logs/final_v101}
mkdir -p "$OUT"
docker build -q -t common390027-verifier:local "$TASK/tests" || { echo BUILD FAILED; exit 1; }
docker run --rm --network none -v "$TASK/solution/evidence:/check:ro" common390027-verifier:local python3 /check/isolation_check.py > "$OUT/isolation_check.log" 2>&1
echo "isolation exit $?"; grep -E "PASS|FAIL" "$OUT/isolation_check.log" | cut -c1-170

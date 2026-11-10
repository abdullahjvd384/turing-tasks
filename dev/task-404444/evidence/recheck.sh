#!/bin/bash
# Re-run pieces alone: `iso` = exit-path / resource-limit isolation check on an otherwise idle Docker VM (after streams
# A and B of final_validation.sh have finished).
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-404444/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-404444
OUT=$EV/logs/final
VIMG=motiv404444-verifier:local
case "$1" in
iso) docker run --rm --network none -v "$TASK/solution/evidence:/check:ro" $VIMG python3 /check/isolation_check.py > "$OUT/isolation_check.log" 2>&1
     echo "isolation exit $?"; tail -4 "$OUT/isolation_check.log" ;;
esac

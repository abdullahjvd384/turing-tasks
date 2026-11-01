#!/bin/bash
# Re-run pieces of stream B alone: `iso` = exit-path / resource-limit isolation check on an otherwise idle Docker VM;
# `ar` = grade the ar_level control (replay) with the real verifier image.
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-404444/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-404444
OUT=$EV/logs/final
VIMG=motiv404444-verifier:local
case "$1" in
iso) docker run --rm --network none -v "$TASK/solution/evidence:/check:ro" $VIMG python3 /check/isolation_check.py > "$OUT/isolation_check.log" 2>&1
     echo "isolation exit $?"; tail -4 "$OUT/isolation_check.log" ;;
ar)  cd "$EV"; export CONTROLS_TMP=$HOME/motiv404444-controls PYTHONDONTWRITEBYTECODE=1 CONTROLS_OUT=control_results_ar.json SKIP_BUILD=1
     python3 run_controls.py "$TASK" ar_level 2>&1 | tee -a "$OUT/controls.log" ;;
esac

#!/bin/bash
# Science controls and comparator on every hidden dataset, computed once outside the verifier (replayed later).
# usage: bash chain_controls.sh <stream name> <dataset ...>
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
name=$1; shift
export FITS_OUT="$(pwd)/fits_controls_$name.jsonl"
T=../../../tasks/task-392739
EV=$T/solution/evidence
for h in "$@"; do
  for m in stationary_entry free_entry_prevalent free_entry_stationary static_classes ignore_dropout marker_free prevalent_ignore_dropout residual_weibull; do
    python "$EV/run_method.py" "$m" "$T/tests/data/$h" >> "logs/controls_$name.log" 2>&1 || echo "FAILED $m $h" >> "logs/controls_$name.log"
  done
done
echo CONTROLS_DONE >> "logs/controls_$name.log"

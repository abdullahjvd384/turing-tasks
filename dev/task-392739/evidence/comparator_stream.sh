#!/bin/bash
# Comparator and science controls on every hidden dataset, computed once outside the verifier (replayed later).
set -u
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
T=../../../tasks/task-392739
EV=$T/solution/evidence
export FITS_OUT="$(pwd)/fits_hidden.jsonl"
for d in "$T"/tests/data/hidden_*; do
  for m in ade_fit static_mixture scale_dependent ballistic_scaling; do
    python "$EV/run_method.py" "$m" "$d" || echo "FAILED $m $d"
  done
done
echo SCIENCE_DONE
for d in "$T"/tests/data/hidden_*; do
  python "$EV/run_method.py" comparator "$d" || echo "FAILED comparator $d"
done
echo COMPARATOR_DONE

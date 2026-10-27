#!/bin/bash
set -u
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
T=../../../tasks/task-394683
EV=$T/solution/evidence
export FITS_OUT="$(pwd)/fits_hidden.jsonl"
for d in "$T"/tests/data/hidden_4 "$T"/tests/data/hidden_5 "$T"/tests/data/hidden_6; do
  for m in static_mixture scale_dependent ballistic_scaling; do
    python "$EV/run_method.py" "$m" "$d" || echo "FAILED $m $d"
  done
done
for d in "$T"/tests/data/hidden_5 "$T"/tests/data/hidden_6; do
  python "$EV/run_method.py" ade_fit "$d" || echo "FAILED ade_fit $d"
done
echo SCIENCE_DONE
for d in "$T"/tests/data/hidden_*; do
  python "$EV/run_method.py" comparator "$d" || echo "FAILED comparator $d"
done
echo COMPARATOR_DONE

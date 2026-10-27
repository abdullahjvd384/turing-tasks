#!/bin/bash
# usage: bash comparator_stream3.sh <hidden ids ...>   (two parallel streams: 1 3 5 and 2 4 6)
set -u
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
T=../../../tasks/task-394683
EV=$T/solution/evidence
export FITS_OUT="$(pwd)/fits_comparator_$1.jsonl"
for i in "$@"; do
  python "$EV/run_method.py" comparator "$T/tests/data/hidden_$i" || echo "FAILED comparator hidden_$i"
done
echo COMPARATOR_DONE

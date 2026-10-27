#!/bin/bash
# Comparator on the hidden datasets, sequentially: bash chain_comp.sh <stream> <dataset ...>
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
name=$1; shift
export FITS_OUT="$(pwd)/fits_controls_comp_$name.jsonl"
T=../../../tasks/task-392739
for h in "$@"; do
  python "$T/solution/evidence/run_method.py" comparator "$T/tests/data/$h" >> "logs/comp_$name.log" 2>&1 || echo "FAILED comparator $h" >> "logs/comp_$name.log"
done
echo COMP_DONE >> "logs/comp_$name.log"

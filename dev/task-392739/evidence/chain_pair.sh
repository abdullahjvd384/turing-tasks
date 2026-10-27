#!/bin/bash
# Reference on the given hidden datasets (two at a time): bash chain_pair.sh <fits name> <dataset> <dataset>
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 FITS_OUT="$(pwd)/$1.jsonl"
T=../../../tasks/task-392739
name=$1; shift
for h in "$@"; do python "$T/solution/evidence/run_method.py" reference "$T/tests/data/$h" > "logs/${name}_$h.log" 2>&1 & done
wait
echo PAIR_DONE >> "logs/${name}_pair.log"

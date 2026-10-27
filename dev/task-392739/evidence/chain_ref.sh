#!/bin/bash
# Reference on every hidden dataset, two datasets at a time (each uses 2 worker processes).
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 FITS_OUT="$(pwd)/${1:-fits_v1}.jsonl"
T=../../../tasks/task-392739
for pair in "hidden_1 hidden_2" "hidden_3 hidden_4" "hidden_5 hidden_6"; do
  for h in $pair; do python "$T/solution/evidence/run_method.py" reference "$T/tests/data/$h" > "logs/${1:-fits_v1}_$h.log" 2>&1 & done
  wait
done
echo CHAIN_DONE

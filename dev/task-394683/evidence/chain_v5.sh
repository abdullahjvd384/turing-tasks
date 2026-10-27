#!/bin/bash
# Run the v5 reference on the remaining hidden datasets, two at a time.
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 FITS_OUT="$(pwd)/fits_v5.jsonl"
T=../../../tasks/task-394683
for pair in "hidden_1 hidden_4" "hidden_5 hidden_6"; do
  for h in $pair; do python "$T/solution/evidence/run_method.py" reference "$T/tests/data/$h" > "logs/v5_$h.log" 2>&1 & done
  wait
done
echo CHAIN_DONE

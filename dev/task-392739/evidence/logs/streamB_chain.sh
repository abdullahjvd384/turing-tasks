#!/bin/bash
# Stream B: comparator and naive shortcuts on the 8 task datasets via run_method.py (one process at a time)
cd "c:/Users/abdul/OneDrive/Desktop/Turing-tasks"
export FITS_OUT=dev/task-392739/evidence/fits.jsonl PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1
DS="tasks/task-392739/environment/data/dataset_1 tasks/task-392739/environment/data/dataset_2 tasks/task-392739/environment/data/dataset_3 tasks/task-392739/tests/data/hidden_1 tasks/task-392739/tests/data/hidden_2 tasks/task-392739/tests/data/hidden_3 tasks/task-392739/tests/data/hidden_4 tasks/task-392739/tests/data/hidden_5"
for m in comparator naive_hawkes rescaled_naive detected_parents; do
  for d in $DS; do
    python tasks/task-392739/solution/evidence/run_method.py $m $d || echo "FAILED $m $d"
  done
done
echo CHAIN_DONE

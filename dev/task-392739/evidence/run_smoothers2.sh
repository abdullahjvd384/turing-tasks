#!/bin/bash
# Smoother controls at further widths (15, 20, 45 days) on the five hidden datasets; two fit processes.
cd "$(dirname "$0")/../../.."
export FITS_OUT=dev/task-392739/evidence/fits.jsonl PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run() { for w in "$@"; do for k in 1 2 3 4 5; do python tasks/task-392739/solution/evidence/run_method.py smoother_${w}d tasks/task-392739/tests/data/hidden_$k; done; done; }
run 15 45 > dev/task-392739/evidence/logs/smoother_15_45.log 2>&1 &
run 20 > dev/task-392739/evidence/logs/smoother_20.log 2>&1 &
wait

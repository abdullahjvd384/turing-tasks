#!/bin/bash
# Generic smoother controls (two widths) on the five hidden datasets; widths in sequence (one fit process, memory).
cd "$(dirname "$0")/../../.."
export FITS_OUT=dev/task-392739/evidence/fits.jsonl PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for w in 7d 30d; do   # sequential: one fit process (memory)
  ( for k in 1 2 3 4 5; do python tasks/task-392739/solution/evidence/run_method.py smoother_$w tasks/task-392739/tests/data/hidden_$k; done ) > dev/task-392739/evidence/logs/smoother_$w.log 2>&1
done
wait
tail -n 3 dev/task-392739/evidence/logs/smoother_*.log

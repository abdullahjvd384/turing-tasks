#!/bin/bash
# Run every "method dataset" line of a job file through run_method.py (records to fits.jsonl), one at a time.
cd "$(dirname "$0")/../../.."
export FITS_OUT=dev/task-392739/evidence/fits.jsonl PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
while read -r m d; do
  .venv/Scripts/python.exe tasks/task-392739/solution/evidence/run_method.py "$m" "$d" || echo "FAILED $m $d"
done < "$1"

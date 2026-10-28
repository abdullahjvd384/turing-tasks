#!/bin/bash
# Run every method on every final dataset through run_method.py (records -> fits.jsonl, stamped with the SHA-256 of
# cases.csv). usage: bash run_jobs.sh <job list file>   (lines: "<method> <dataset dir>")
cd "$(dirname "$0")/../../.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1
export FITS_OUT=dev/task-392739/evidence/fits.jsonl
while read -r method d; do
    [ -z "$method" ] && continue
    echo "START $method $d $(date +%T)"
    .venv/Scripts/python.exe tasks/task-392739/solution/evidence/run_method.py "$method" "$d" || echo "FAILED $method $d"
done < "$1"
echo "JOBS_DONE $(date +%T)"

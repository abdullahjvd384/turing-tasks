#!/bin/bash
# usage: bash run_jobs.sh JOBS NPROC   (line: <out_json> <script> <data_dir> [flags]); run from this folder
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
cd "$(dirname "$0")"; mkdir -p out
grep -v '^#' "$1" | xargs -P "${2:-2}" -L 1 bash -c 'out=$0; [ -s "$out" ] && exit 0; s=$1; d=$2; shift 2; if [ "$s" = ref.py ]; then ../../../.venv/Scripts/python.exe ref.py --data-dir "$d" --output "$out" --diag "${out%.json}.diag.json" "$@" > "${out%.json}.log" 2>&1; else ../../../.venv/Scripts/python.exe "$s" "$d" "$out" "$@" > "${out%.json}.log" 2>&1; fi'
echo DONE "$1"

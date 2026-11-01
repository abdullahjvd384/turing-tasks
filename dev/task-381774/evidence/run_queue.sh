#!/bin/bash
# usage: run_queue.sh JOBS_FILE NPROC   (job line: <out_json> <script> <data_dir> [flags], run from the repo root)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
cd "$(dirname "$0")/../../.."
grep -v '^#' "$1" | xargs -P "${2:-4}" -L 1 bash -c 'out=$0; [ -s "$out" ] && exit 0; mkdir -p "$(dirname "$out")"; .venv/Scripts/python.exe "$1" "$2" "$out" "${@:3}" > "${out%.json}.log" 2>&1'
echo DONE "$1"

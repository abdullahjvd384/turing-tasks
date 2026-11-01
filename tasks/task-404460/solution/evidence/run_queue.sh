#!/bin/bash
# usage: run_queue.sh JOBS_FILE NPROC   (job line: <out_json> <script> <data_dir> [flags]; paths relative to dev/task-404460;
# each fit is tried up to three times: OneDrive sync occasionally breaks a file open at start)
# every script is called as: python <script> --data-dir <data_dir> --output <out_json> [flags]
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
cd "$(dirname "$0")/.."
grep -v '^#' "$1" | grep -v '^$' | xargs -P "${2:-4}" -L 1 bash -c 'out=$0; [ -s "$out" ] && exit 0; mkdir -p "$(dirname "$out")"; s=$(date +%s); for try in 1 2 3; do ../../.venv/Scripts/python.exe "$1" --data-dir "$2" --output "$out" "${@:3}" > "${out%.json}.log" 2>&1 && break; sleep 5; done; echo "$out $? $(( $(date +%s) - s ))s" >> "${0%/*}/../queue_done.txt"'
echo DONE "$1"

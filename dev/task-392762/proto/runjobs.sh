#!/bin/bash
# usage: bash runjobs.sh jobs.txt NPAR ; each line = python args, run with the venv, log to logs/
cd "$(dirname "$0")"; mkdir -p logs out
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PY=../../../.venv/Scripts/python.exe
run() { name=$(echo "$*" | sed -E 's/.*--output out\/([^ ]+)\.json.*/\1/'); s=$(date +%s); $PY $* > logs/$name.log 2>&1; echo "$name rc=$? $(( $(date +%s)-s ))s"; }
export -f run; export PY
cat "$1" | xargs -P "$2" -I{} bash -c 'run {}'

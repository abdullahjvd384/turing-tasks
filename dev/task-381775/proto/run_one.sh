#!/bin/bash
# usage: run_one.sh <sem.py args...>   (last arg = output json; log next to it in logs/)
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR="$TEMP/nbc381775b" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out="${@: -1}"; mkdir -p "$(dirname "$out")/logs"
../../../.venv/Scripts/python.exe sem.py "$@" > "$(dirname "$out")/logs/$(basename "$out").log" 2>&1
echo "done $(basename "$out") rc=$? $(date +%H:%M:%S)"

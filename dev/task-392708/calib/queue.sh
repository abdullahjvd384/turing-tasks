#!/bin/bash
# usage: bash queue.sh JOBFILE NWORKERS
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=../../../.venv/Scripts/python.exe
grep -v '^#' "$1" | grep . | xargs -P "$2" -L 1 $PY run_method.py

#!/bin/bash
# usage: bash run_q.sh JOBS NPAR   (each line: METHOD DATA_DIR OUT_STEM)
cd "$(dirname "$0")"; mkdir -p cal/logs
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
one() { s=$(date +%s); n=$(basename $3); ../../.venv/Scripts/python.exe runfit.py $1 $2 $3 > cal/logs/$n.log 2>&1; echo "$n rc=$? $(( $(date +%s)-s ))s"; }
export -f one
xargs -P "$2" -L 1 bash -c 'one $0 $1 $2' < "$1"

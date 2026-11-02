#!/bin/bash
# usage: run_ref.sh RUN_DIR OUT_JSON [extra estimate.py args]
export PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR="$TEMP/nbc381775ref" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"
s=$(date +%s)
../../../.venv/Scripts/python.exe ${SCRIPT:-estimate.py} --data-dir "$1" --output "$2" --diag "${@:3}" > "$2.log" 2>&1
echo "done $(basename $2) rc=$? $(( $(date +%s) - s ))s $(date +%H:%M:%S)"

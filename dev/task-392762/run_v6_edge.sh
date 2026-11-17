#!/bin/bash
# Class-edge fits for the whole-class tolerance rule (L2 review 2026-11-17): ref on edge k2/k3, alternatives on k0/k1.
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PY=../../.venv/Scripts/python.exe
run() { m=$1; f=$2; [ -s cal/out/${m}_$f.json ] && { echo "skip $m $f"; return; }
  s=$(date +%s); $PY runfit.py $m cal/data/$f cal/out/${m}_$f > cal/logs/${m}_$f.log 2>&1; echo "$m $f rc=$? $(( $(date +%s)-s ))s"; }
export -f run; export PY
xargs -P 5 -L 1 bash -c 'run "$0" "$1"' < jobs_v6_edge.txt

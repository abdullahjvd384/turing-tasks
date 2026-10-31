#!/bin/bash
# kill-fast queue: 3 files x 3 modes, 4 workers (all cores free, author 2026-10-31)
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=../../../.venv/Scripts/python.exe
mkdir -p logs
run() { $PY fit.py data/$1 $2 --sweeps 300 --out res.jsonl > logs/$1_$2.log 2>&1; }
( run p1 full; run p1 win ) &
( run p2 full; run p2 win ) &
( run p3 full; run p3 win ) &
( run p1 mar; run p2 mar; run p3 mar ) &
wait

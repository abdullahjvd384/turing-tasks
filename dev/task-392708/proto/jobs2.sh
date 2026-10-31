#!/bin/bash
# round 2: stronger shortcuts (cnomh, winint) + full from an opposite start (a0 0.25)
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=../../../.venv/Scripts/python.exe
run() { $PY fit.py data/$1 $2 --sweeps 300 --out res2.jsonl "${@:3}" > logs/$1_$2$3$4.log 2>&1; }
( run p1 cnomh; run p1 winint; run p3 full --a0 0.25 ) &
( run p2 cnomh; run p2 winint ) &
( run p3 cnomh; run p3 winint ) &
( run p1 full --a0 0.25; run p2 full --a0 0.25 ) &
wait

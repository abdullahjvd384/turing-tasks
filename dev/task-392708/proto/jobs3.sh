#!/bin/bash
# round 3: storage variants q (2-min segments, keep 35 %) and r (5-min, keep 25 %); win / cnomh / full
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=../../../.venv/Scripts/python.exe
for m in cnomh full win; do for f in q1 r1 q2 r2 q3 r3; do echo "$f $m"; done; done | \
  xargs -P 4 -L 1 bash -c '$0 fit.py data/$1 $2 --sweeps 300 --out res3.jsonl > logs/$1_$2.log 2>&1' $PY

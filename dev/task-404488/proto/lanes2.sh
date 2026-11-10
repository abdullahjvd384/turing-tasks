#!/bin/bash
cd "$(dirname "$0")"
PY=../../../.venv/Scripts/python.exe
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
run_lane() { while read -r m d; do [ -z "$m" ] && continue; $PY run_proto.py $m $d res4.jsonl >> lane2_$1.log 2>&1; done < $2; }
for L in 0 1 2 3; do run_lane $L jobs2_$L.txt & done
wait

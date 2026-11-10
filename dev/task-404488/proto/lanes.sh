#!/bin/bash
# kill-fast round 1: three lanes, each a list of "MODE DATA" lines; results appended to res1.jsonl
cd "$(dirname "$0")"
PY=../../../.venv/Scripts/python.exe
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
run_lane() { while read -r m d; do [ -z "$m" ] && continue; $PY run_proto.py $m data/$d res1.jsonl >> lane_$1.log 2>&1; done < $2; }
for L in 0 1 2 3; do run_lane $L jobs1_$L.txt & echo "lane $L pid $!" >> pids.txt; done
wait

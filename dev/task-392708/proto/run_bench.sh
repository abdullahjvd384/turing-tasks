#!/bin/bash
# kill-fast bench: two fits at a time (machine shared with other sessions)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PY=../../../.venv/Scripts/python
mkdir -p res
jobs_list=()
for b in b1 b2 b3; do for m in ref pertrade novol twostage; do jobs_list+=("$b $m"); done; done
run() { set -- $1; [ -f res/$1_$2.json ] || $PY ref.py data/$1 res/$1_$2.json --mode $2 > res/$1_$2.log 2>&1; }
i=0
for j in "${jobs_list[@]}"; do
  run "$j" &
  i=$((i+1)); if [ $((i % 2)) -eq 0 ]; then wait; fi
done
wait
echo BENCH DONE

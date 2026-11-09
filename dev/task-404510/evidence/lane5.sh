#!/bin/bash
# usage: lane5.sh <valdir> "<bash pids>" "<tag>:<estimator.py>:<name>" ...  (full sweeps, large guard; one retry)
cd /c/Users/abdul/OneDrive/Desktop/Turing-tasks
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/nbc404510 ETAS_GUARD=3000 IND_GUARD=3000 ETAS_DEBUG=1
V=$1; WP=$2; shift 2
for p in $WP; do while kill -0 $p 2>/dev/null; do sleep 20; done; done
for j in "$@"; do
  IFS=: read TAG E N <<< "$j"
  for attempt in 1 2; do
    s=$(date +%s)
    .venv/Scripts/python.exe $E --data-dir $V/d_$N --output $V/${TAG}_$N.json < /dev/null 2> $V/${TAG}_$N.log
    [ -s $V/${TAG}_$N.json ] && break
    sleep 5
  done
  echo "$TAG $N $(( $(date +%s) - s ))s $(cat $V/${TAG}_$N.json 2>/dev/null)" >> $V/lane_results.txt
done

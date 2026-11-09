#!/bin/bash
# usage: lane6.sh <valdir> "<tag>:<estimator.py>:<name>" ...   correct methods: full sweeps; controls (tags nolevel,
# smoother_*): 100 sweeps; large guards (fixed sweeps, deterministic); one retry per job
cd /c/Users/abdul/OneDrive/Desktop/Turing-tasks
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/nbc404510 ETAS_GUARD=3000 IND_GUARD=3000 ETAS_DEBUG=1
V=$1; shift
for j in "$@"; do
  IFS=: read TAG E N <<< "$j"
  case $TAG in nolevel|smoother_*) SW=100;; *) SW=200;; esac
  for attempt in 1 2; do
    s=$(date +%s)
    ETAS_SWEEPS=$SW .venv/Scripts/python.exe $E --data-dir $V/d_$N --output $V/${TAG}_$N.json < /dev/null 2> $V/${TAG}_$N.log
    [ -s $V/${TAG}_$N.json ] && break
    sleep 5
  done
  echo "$TAG $N $(( $(date +%s) - s ))s $(cat $V/${TAG}_$N.json 2>/dev/null)" >> $V/lane_results.txt
done

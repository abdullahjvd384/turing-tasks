#!/bin/bash
# usage: lane2.sh <valdir> then pairs "<tag>:<estimator.py>:<name>" ; fixed sweeps (large guards) for determinism
cd /c/Users/abdul/OneDrive/Desktop/Turing-tasks
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/nbc404510 ETAS_GUARD=3000 IND_GUARD=3000 ETAS_DEBUG=1
V=$1; shift
for j in "$@"; do
  IFS=: read TAG E N <<< "$j"
  s=$(date +%s)
  .venv/Scripts/python.exe $E --data-dir $V/d_$N --output $V/${TAG}_$N.json 2> $V/${TAG}_$N.log
  echo "$TAG $N $(( $(date +%s) - s ))s $(cat $V/${TAG}_$N.json)" >> $V/lane_results.txt
done

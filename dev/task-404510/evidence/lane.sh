#!/bin/bash
# usage: lane.sh <valdir> <estimator.py> <tag> <name>...   runs the estimator on <valdir>/d_<name>, writes <valdir>/<tag>_<name>.json
cd /c/Users/abdul/OneDrive/Desktop/Turing-tasks
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/nbc404510
V=$1; E=$2; TAG=$3; shift 3
for n in "$@"; do
  s=$(date +%s)
  ETAS_DEBUG=1 .venv/Scripts/python.exe $E --data-dir $V/d_$n --output $V/${TAG}_$n.json 2> $V/${TAG}_$n.log
  echo "$n $(( $(date +%s) - s ))s $(cat $V/${TAG}_$n.json)" >> $V/${TAG}_lane.txt
done

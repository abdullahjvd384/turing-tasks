#!/bin/bash
# usage: run_q.sh <jobs file>   lines: <out_stem> <data_dir> <script> [args]; 4 workers, 3 attempts per fit
cd "$(dirname "$0")"
export PY=../../.venv/Scripts/python.exe
one() { o=$1; d=$2; shift 2; s=$(date +%s)
  for a in 1 2 3; do
    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 $PY "$@" --data-dir $d --output cal/$o.json --diag cal/$o.diag.json > cal/$o.log 2>&1 && break
    echo "retry $a" >> cal/$o.log
  done
  echo "$o exit=$? $(( $(date +%s) - s ))s"; }
export -f one
xargs -P ${WORKERS:-4} -L 1 bash -c 'one "$@"' _ < $1

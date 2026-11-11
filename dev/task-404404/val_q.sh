#!/bin/bash
# usage: val_q.sh <jobs file>; lines: <out_stem> <data_dir> [args]; 4 workers; outputs valout/
cd "$(dirname "$0")"
export PY=../../.venv/Scripts/python.exe
one() { o=$1; d=$2; shift 2; s=$(date +%s)
  for a in 1 2 3; do
    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 $PY ../../tasks/task-404404/solution/estimate.py "$@" --data-dir $d --output valout/$o.json --diag valout/$o.diag.json > valout/$o.log 2>&1 && break
    echo "retry $a" >> valout/$o.log
  done
  echo "$o exit=$? $(( $(date +%s) - s ))s"; }
export -f one
xargs -P ${WORKERS:-4} -L 1 bash -c 'one "$@"' _ < $1

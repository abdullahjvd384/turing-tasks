#!/bin/bash
# usage: runq.sh <jobs file>; lines: <out_stem> <data_dir> [args]; 4 workers
cd "$(dirname "$0")"
export PY=../../../.venv/Scripts/python.exe
one() { o=$1; d=$2; shift 2; s=$(date +%s)
  PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 $PY ref.py "$@" --data-dir $d --output out/$o.json --diag out/$o.diag.json > out/$o.log 2>&1
  echo "$o exit=$? $(( $(date +%s) - s ))s"; }
export -f one
xargs -P ${WORKERS:-4} -L 1 bash -c 'one "$@"' _ < $1

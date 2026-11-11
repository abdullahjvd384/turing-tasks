#!/bin/bash
# usage: val_q.sh jobs  (lines: <out_stem> <data_dir> [args]); 4 workers; runs solution/estimate.py
cd "$(dirname "$0")"
PY=../../.venv/Scripts/python.exe
one() { o=$1; d=$2; shift 2; s=$(date +%s); PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 $PY ../../tasks/task-390027/solution/estimate.py "$@" --data-dir $d --output valout2/$o.json --diag valout2/$o.diag.json > valout2/$o.log 2>&1; echo "$o exit=$? $(( $(date +%s) - s ))s"; }
export -f one; export PY
xargs -P ${WORKERS:-4} -L 1 bash -c 'one "$@"' _ < $1

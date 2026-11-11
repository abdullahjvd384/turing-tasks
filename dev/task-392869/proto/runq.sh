#!/bin/bash
# usage: runq.sh jobs.txt  (lines: <name> <data> <args...>), 4 workers
cd "$(dirname "$0")"
PY=../../../.venv/Scripts/python.exe
run() { n=$1; d=$2; shift 2; s=$(date +%s); PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 $PY "$@" --data-dir $d --output out/$n.json > out/$n.log 2>&1; echo "$n exit=$? $(( $(date +%s) - s ))s"; }
export -f run; export PY
xargs -P 4 -L 1 bash -c 'run "$@"' _ < $1

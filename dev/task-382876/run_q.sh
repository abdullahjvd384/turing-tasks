#!/bin/bash
# usage: run_q.sh <method> <data_dir> <out_stem> [extra args]   (method: ref | pooled | nolevel | <script.py>)
cd "$(dirname "$0")"
PY=../../.venv/Scripts/python.exe
m=$1; d=$2; o=$3; shift 3
case $m in
  ref) cmd="../../tasks/task-382876/solution/estimate.py" ;;
  pooled) cmd="../../tasks/task-382876/solution/estimate.py --pooled" ;;
  nolevel) cmd="../../tasks/task-382876/solution/estimate.py --nolevel" ;;
  noburst) cmd="../../tasks/task-382876/solution/estimate.py --noburst" ;;
  noinherit) cmd="../../tasks/task-382876/solution/estimate.py --noinherit" ;;
  pooled_nolevel) cmd="../../tasks/task-382876/solution/estimate.py --pooled --nolevel" ;;
  mmpp) cmd="alt/mmpp/estimate.py" ;;
  ar) cmd="alt/ar/estimate.py" ;;
  smoother_s3) cmd="../../tasks/task-382876/solution/evidence/smoother_wrap.py --smooth 3" ;;
  smoother_s15) cmd="../../tasks/task-382876/solution/evidence/smoother_wrap.py --smooth 15" ;;
  *) cmd="$m" ;;
esac
s=$(date +%s)
for a in 1 2 3; do
  PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 $PY $cmd --data-dir $d --output cal/$o.json --diag cal/$o.diag.json "$@" > cal/$o.log 2>&1 && break
  echo "retry $a" >> cal/$o.log
done
echo "$o exit=$? $(( $(date +%s) - s ))s"

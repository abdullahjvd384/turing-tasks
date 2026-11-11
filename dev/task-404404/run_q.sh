#!/bin/bash
# usage: run_q.sh <jobs file>   lines: <out_stem> <data_dir> <script> [args]; 4 workers (WORKERS), 3 attempts per fit
# Outputs cal/<out_stem>.json, .diag.json, .log. Scripts: ../../tasks/task-404404/solution/estimate.py (reference and
# its control switches), alt/mmpp/estimate.py and alt/ar/estimate.py (the correct alternatives, staged below exactly
# as run_controls.py stage() builds their live estimator directories: wrapper estimate.py + alternatives.py +
# ref_core.py = a copy of solution/estimate.py), ../../tasks/task-404404/solution/evidence/smoother_wrap.py.
cd "$(dirname "$0")"
export PY=../../.venv/Scripts/python.exe
T=../../tasks/task-404404/solution
mkdir -p cal
for lv in mmpp ar; do mkdir -p alt/$lv
  cmp -s $T/estimate.py alt/$lv/ref_core.py || cp $T/estimate.py alt/$lv/ref_core.py
  cmp -s $T/evidence/alternatives.py alt/$lv/alternatives.py || cp $T/evidence/alternatives.py alt/$lv/alternatives.py
  printf 'import os, sys\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\nimport alternatives\n\nalternatives.main("%s")\n' $lv > alt/$lv/estimate.py.new
  cmp -s alt/$lv/estimate.py.new alt/$lv/estimate.py && rm -f alt/$lv/estimate.py.new || mv -f alt/$lv/estimate.py.new alt/$lv/estimate.py
done
one() { o=$1; d=$2; shift 2; s=$(date +%s); rc=1
  for a in 1 2 3; do
    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 $PY "$@" --data-dir $d --output cal/$o.json --diag cal/$o.diag.json > cal/$o.log 2>&1
    rc=$?; [ $rc = 0 ] && break
    echo "retry $a (exit $rc)" >> cal/$o.log
  done
  echo "$o exit=$rc $(( $(date +%s) - s ))s"; }
export -f one
xargs -P ${WORKERS:-4} -L 1 bash -c 'one "$@"' _ < $1

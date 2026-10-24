#!/bin/bash
# "<method> <dataset>": ref through timed_run.py with solution/estimate.py, comparator likewise, controls via run_control.py
cd /c/Users/abdul/OneDrive/Desktop/Turing-tasks
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=.venv/Scripts/python
m=$1; ds=$2
[ -f "dev/task-393545/evidence/fits/${m}_${ds}.json" ] && exit 0
case "$m" in beta_095|beta_099|surprise) exit 0 ;; esac   # non-crux variants: not re-run (16-point records shipped)
case "$m" in
  ref) $P dev/task-393545/evidence/timed_run.py tasks/task-393545/solution/estimate.py ref "$ds" ;;
  comparator) $P dev/task-393545/evidence/timed_run.py tasks/task-393545/solution/evidence/comparator.py comparator "$ds" ;;
  *) $P dev/task-393545/evidence/run_control.py "$m" "$ds" ;;
esac

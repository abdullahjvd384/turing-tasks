#!/bin/bash
# one job: "<method> <dataset>"; comparator runs through timed_run.py, controls through run_control.py
cd /c/Users/abdul/OneDrive/Desktop/Turing-tasks
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=.venv/Scripts/python
m=$1; ds=$2
[ -f "dev/task-393545/evidence/fits/${m}_${ds}.json" ] && exit 0
if [ "$m" = comparator ]; then
  $P dev/task-393545/evidence/timed_run.py tasks/task-393545/solution/evidence/comparator.py comparator "$ds"
else
  $P dev/task-393545/evidence/run_control.py "$m" "$ds"
fi

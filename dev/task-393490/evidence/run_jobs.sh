#!/bin/bash
# Run a list of fits sequentially (one stream). Each line of the job file: "<method> <dataset>".
# reference -> run_reference.py; comparator -> comparator.py; anything else -> science_controls.py
cd /c/Users/abdul/OneDrive/Desktop/Turing-tasks
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1
P=.venv/Scripts/python
EV=tasks/task-393490/solution/evidence
while read -r m ds; do
  [ -z "$m" ] && continue
  case "$ds" in
    hidden_*) dir=tasks/task-393490/tests/data/$ds; flag=--hidden ;;
    *)        dir=tasks/task-393490/environment/data/$ds; flag= ;;
  esac
  echo "$(date +%H:%M:%S) start $m $ds"
  case "$m" in
    reference)  $P $EV/run_reference.py "$dir" $flag ;;
    comparator) $P $EV/comparator.py "$dir" $flag ;;
    *)          $P $EV/science_controls.py "$m" "$dir" $flag ;;
  esac
  echo "$(date +%H:%M:%S) end $m $ds rc=$?"
done < "$1"
echo STREAM_DONE

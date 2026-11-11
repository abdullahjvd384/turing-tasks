#!/bin/bash
# Generate the shipped suite into the task folder and calibration replicates k=1..3 of every hidden spec.
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
G=tasks/task-392869/tests/generate_data.py
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
{
  echo "main"
  for k in 1 2 3; do for i in 1 2 3 4 5 6; do echo "hidden/dataset_$i $k"; done; done
} | xargs -P 4 -L 1 bash -c '
if [ "$0" = main ]; then '$PY' '$G' tasks/task-392869 --dev-truth dev/task-392869/dev_truth.json > dev/task-392869/gen_main.log 2>&1; echo "main $?";
else d=dev/task-392869/val/hidden_${0##*_}_k$1; '$PY' '$G' $d --only $0 --seed-offset $1 > /dev/null 2>&1; echo "$d $?"; fi'

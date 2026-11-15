#!/bin/bash
# Phase 1 of the heavy jobs: spec validation on fresh realisations (seed offset 1) of all nine specifications,
# reference and the shared-fertility control on each. Generates data, writes jobs_val.txt, runs it with 4 workers.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
V=dev/task-380007/val
: > dev/task-380007/jobs_val.txt
for name in dev/dataset_1 dev/dataset_2 dev/dataset_3 hidden/dataset_1 hidden/dataset_2 hidden/dataset_3 hidden/dataset_4 hidden/dataset_5 hidden/dataset_6; do
  tag=$(echo "$name" | sed 's#dev/dataset_#d#; s#hidden/dataset_#h#')
  [ -f "$V/${tag}_k1/truth.json" ] || $PY tasks/task-380007/tests/generate_data.py "$V/${tag}_k1" --only "$name" --seed-offset 1 > /dev/null
  for m in ref indep shared; do echo "$m $V/${tag}_k1 $V/out/${m}_${tag}_k1.json" >> dev/task-380007/jobs_val.txt; done
done
$PY dev/task-380007/run_queue.py dev/task-380007/jobs_val.txt 6

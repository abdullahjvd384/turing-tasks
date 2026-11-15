#!/bin/bash
# Misclassification study: reference on h1/h3/h6 (offset 1) with cause misperceived at rates 0, 0.1, 0.2, 0.3.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
V=dev/task-380007/misclass
: > dev/task-380007/jobs_misclass.txt
for s in 1 3 6; do for e in 0 0.1 0.2 0.3; do
  tag=h${s}_e${e/./}
  [ -f "$V/$tag/truth.json" ] || $PY tasks/task-380007/solution/evidence/misclassification.py hidden/dataset_$s $e "$V/$tag" 1
  echo "ref $V/$tag $V/out/ref_$tag.json" >> dev/task-380007/jobs_misclass.txt
done; done
$PY dev/task-380007/run_queue.py dev/task-380007/jobs_misclass.txt 4

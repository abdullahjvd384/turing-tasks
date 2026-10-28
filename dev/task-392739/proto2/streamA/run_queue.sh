#!/bin/bash
# Job queue: reference on the 7 remaining datasets, then both science variants on all 8.
# Worker 1 always runs; worker 2 takes a job only while Stream B has no heavy process.
cd "c:/Users/abdul/OneDrive/Desktop/Turing-tasks"
export FITS_OUT=dev/task-392739/evidence/fits.jsonl PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1
Q=dev/task-392739/proto2/streamA/queue.txt; L=dev/task-392739/proto2/streamA/queue.lock
D=tasks/task-392739; : > $Q
for d in hidden_1 hidden_2 hidden_3 hidden_4 hidden_5 dataset_2 dataset_3; do echo "reference $D/tests/data/$d" | sed "s#tests/data/dataset#environment/data/dataset#" >> $Q; done
for m in tracing_ignored constant_importation; do
  for d in hidden_1 hidden_2 hidden_3 hidden_4 hidden_5 dataset_1 dataset_2 dataset_3; do echo "$m $D/tests/data/$d" | sed "s#tests/data/dataset#environment/data/dataset#" >> $Q; done
done
take() { while ! mkdir $L 2>/dev/null; do sleep 1; done; job=$(head -n 1 $Q); sed -i '1d' $Q; rmdir $L; echo "$job"; }
streamB_busy() { wmic process where "name='python.exe'" get CommandLine 2>/dev/null | grep -qiE "run_fast|comparator|streamB"; }
worker() {
  while true; do
    if [ "$1" = 2 ] && streamB_busy; then sleep 30; [ -s $Q ] || break; continue; fi
    job=$(take); [ -z "$job" ] && break
    set -- "$1" $job
    timeout 1700 python $D/solution/evidence/run_method.py $2 $3 >> dev/task-392739/proto2/streamA/queue_runs.log 2>&1 || echo "FAILED $2 $3" >> dev/task-392739/proto2/streamA/queue_runs.log
    set -- "$1"
  done
}
worker 1 & worker 2 & wait
echo QUEUE_DONE >> dev/task-392739/proto2/streamA/queue_runs.log

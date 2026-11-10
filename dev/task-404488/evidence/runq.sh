#!/bin/bash
# usage: runq.sh <jobs.txt> <out.jsonl> [workers=4]; each job line: method_file data_dir tag [CONTROL]
# each worker appends to <out.jsonl>.w<k> (no interleaving); paths relative to this directory
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUTF8=1
PY=../../../.venv/Scripts/python.exe
RM=../../../tasks/task-404488/solution/evidence/run_method.py
J=$1; OUT=$2; NW=${3:-4}
for k in $(seq 0 $((NW - 1))); do
  ( awk -v n=$NW -v k=$k 'NR % n == k' "$J" | while read -r mf dd tg ctl; do
      [ -z "$mf" ] && continue
      CONTROL=$ctl $PY $RM "$mf" "$dd" "$OUT.w$k" "$tg" >> "$OUT.log" 2>&1
    done ) &
done
wait
echo ALLDONE >> "$OUT.log"

#!/bin/bash
# usage: runq.sh <jobs.txt> <out.jsonl> [workers=2]; each job line: method_file data_dir tag [CONTROL]
# each worker appends to <out.jsonl>.w<k> (no interleaving); merge with cat afterwards
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1
PY=../../../.venv/Scripts/python.exe
J=$1; OUT=$2; NW=${3:-2}
for k in $(seq 0 $((NW - 1))); do
  ( awk -v n=$NW -v k=$k 'NR % n == k' "$J" | while read -r mf dd tg ctl; do
      [ -z "$mf" ] && continue
      CONTROL=$ctl $PY run_method.py "$mf" "$dd" "$OUT.w$k" "$tg" >> "$OUT.log" 2>&1
    done ) &
done
wait

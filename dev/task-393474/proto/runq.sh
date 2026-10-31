#!/bin/bash
# usage: runq.sh queue_file out_jsonl ; each line: data_dir mode sweeps seed ; two workers
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
PY=../../../.venv/Scripts/python.exe
Q=$1; OUT=$2
worker() { while read -r d m s sd glo ghi; do G_LO=${glo:-0.4} G_HI=${ghi:-0.9} $PY sem.py $d $m $s $sd >> $OUT.$BASHPID 2>> err.log; done; }
awk 'NR%2==1' $Q | worker &
awk 'NR%2==0' $Q | worker &
wait

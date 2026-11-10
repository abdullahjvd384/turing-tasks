#!/bin/bash
# usage: run1.sh name mode seed
cd "$(dirname "$0")"
PY=../../../.venv/Scripts/python.exe
flag=""; [ "$2" = pooled ] && flag="--pooled"; [ "$2" = nolevel ] && flag="--nolevel"
s=$(date +%s)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 $PY ref.py --data-dir data/$1 --output out/$1_$2_s$3.json --seed $3 $flag > out/$1_$2_s$3.log 2>&1
echo "$1 $2 $3 done $(( $(date +%s) - s ))s"

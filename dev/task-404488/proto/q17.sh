#!/bin/bash
cd "$(dirname "$0")"
until grep -q ALLDONE q16.out 2>/dev/null; do sleep 20; done
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cat q17.txt | xargs -P 4 -L 1 bash -c '../../../.venv/Scripts/python.exe run_proto.py $0 ../val/$1 res17.jsonl 600 0 > r17_$0_$1.log 2>&1'
echo ALLDONE

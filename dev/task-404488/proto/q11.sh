#!/bin/bash
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cat q11.txt | xargs -P 4 -L 1 bash -c '../../../.venv/Scripts/python.exe run_proto.py ref ../val/$0 res11.jsonl 600 $1 > r11_$0_$1.log 2>&1'
echo ALLDONE

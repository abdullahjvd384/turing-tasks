#!/bin/bash
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
bash ../val/gen_val.sh 5 && bash ../val/gen_val.sh 6
ls ../val | grep -c "^k[56]_"
cat q15.txt | xargs -P 4 -L 1 bash -c '../../../.venv/Scripts/python.exe run_proto.py $0 ../val/$1 res15.jsonl 600 0 > r15_$0_$1.log 2>&1'
echo ALLDONE

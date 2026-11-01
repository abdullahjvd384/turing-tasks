#!/bin/bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUTF8=1
cd "$(dirname "$0")"
cat jobs_p1.txt | xargs -P 2 -L 1 bash -c 'out=$3; ../../../.venv/Scripts/python.exe "$@" > ${out%.json}.log 2>&1' _
echo DONE > p1/all.done

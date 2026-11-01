#!/bin/bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1
cd "$(dirname "$0")/.."
cat val/jobs_k1.txt | xargs -P 4 -I{} bash -c 'n=$(basename {}); ../../.venv/Scripts/python.exe proto/semu.py {} val/out/ref_k1_$n.json > val/out/ref_k1_$n.log 2>&1'
echo DONE > val/out/k1.done

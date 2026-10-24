#!/bin/bash
# after the five reference fits: replicate fits for two sets, then nothing else (profile and controls need the tolerance)
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 NUMBA_NUM_THREADS=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u calibrate.py rep_a.jsonl ref hidden_1:1 hidden_3:1 > logs/rep_a.log 2>&1

#!/bin/bash
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 NUMBA_NUM_THREADS=2 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u calibrate.py rep_b.jsonl ref hidden_4:1 hidden_5:1 hidden_1:1 > logs/rep_b.log 2>&1
python -u calibrate.py cmp_b.jsonl comparator hidden_4:0 hidden_5:0 > logs/cmp_b.log 2>&1

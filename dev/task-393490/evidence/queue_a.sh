#!/bin/bash
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 NUMBA_NUM_THREADS=2 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u calibrate.py ref_a.jsonl ref hidden_3:0 >> logs/ref_a.log 2>&1
python -u calibrate.py rep_a.jsonl ref hidden_2:1 hidden_3:1 hidden_1:2 > logs/rep_a.log 2>&1
python -u calibrate.py cmp_a.jsonl comparator hidden_1:0 hidden_2:0 hidden_3:0 > logs/cmp_a.log 2>&1

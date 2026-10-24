#!/bin/bash
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 NUMBA_NUM_THREADS=2 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
until [ "$(wc -l < logs/cmp_a.log 2>/dev/null)" -ge 3 ]; do sleep 20; done
python -u profile_scan.py ref_r0_rescored.jsonl profile_scan.jsonl 0.54 0.52 hidden_1 hidden_2 hidden_3 > logs/profile_a.log 2>&1 &
python -u profile_scan.py ref_r0_rescored.jsonl profile_scan.jsonl 0.54 0.52 hidden_4 hidden_5 > logs/profile_b.log 2>&1 &
wait

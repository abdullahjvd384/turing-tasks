#!/bin/bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
while tasklist //FI "PID eq 11320" | grep -q python || tasklist //FI "PID eq 8344" | grep -q python; do sleep 15; done
for r in 0.35 0.85; do tail -n 1 logs_flag/b16_${r}.log >> flag_results.jsonl; done
( timeout 1500 python ref_sem_flag.py b12 --auto --rho0 0.35 --seed 7 > logs_flag/b12_auto_0.35.log 2>&1 ) &
( timeout 1500 python ref_sem_flag.py b12 --auto --rho0 0.85 --seed 7 > logs_flag/b12_auto_0.85.log 2>&1 ) &
wait
for r in 0.35 0.85; do tail -n 1 logs_flag/b12_auto_${r}.log >> flag_results.jsonl; done
echo CHAIN_DONE

#!/bin/bash
# both starts on every flagged-benchmark outbreak, two processes at a time
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
mkdir -p logs_flag; : > flag_results.jsonl
run() { r0=$1; shift; for n in "$@"; do timeout 1500 python ref_sem_flag.py $n --iters 300 --avg 150 --rho0 $r0 --seed 7 > logs_flag/${n}_${r0}.log 2>&1; tail -n 1 logs_flag/${n}_${r0}.log >> flag_results.jsonl; done; }
run 0.35 b11 b12 b13 b14 b15 b16 b17 b18 &
run 0.85 b11 b12 b13 b14 b15 b16 b17 b18 &
wait

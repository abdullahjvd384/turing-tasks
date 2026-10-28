#!/bin/bash
# two streams of four datasets each; results appended to bench_results.jsonl
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
run() { for n in "$@"; do timeout 1500 python ref_sem.py $n --iters 200 --avg 100 > logs/$n.log 2>&1; tail -n 1 logs/$n.log >> bench_results.jsonl; done; }
mkdir -p logs; : > bench_results.jsonl
run b11 b13 b15 b17 &
run b12 b14 b16 b18 &
wait

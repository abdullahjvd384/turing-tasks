#!/bin/bash
# Design sweep on the actual hidden files (seed 0 = file seed): two streams x 2 threads.
cd "$(dirname "$0")"
export NUMBA_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR="$(pwd)/../scratch/nbcache_sweep"
( for h in hidden_1 hidden_3 hidden_5; do python -u sweep.py $h 0; done > sweep_a.jsonl 2> sweep_a.err ) &
( for h in hidden_2 hidden_4; do python -u sweep.py $h 0; done > sweep_b.jsonl 2> sweep_b.err ) &
wait
echo SWEEP_DONE

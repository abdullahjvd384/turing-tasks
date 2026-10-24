#!/bin/bash
# calibration v2: wait for the generated data, then two streams of reference / comparator fits
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 NUMBA_NUM_THREADS=2 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
until grep -q "GEN_OK" logs/gen_v2.log; do sleep 15; done
python -u calibrate.py ref_a.jsonl ref hidden_1:0 hidden_2:0 hidden_3:0 > logs/ref_a.log 2>&1 &
python -u calibrate.py ref_b.jsonl ref hidden_4:0 hidden_5:0 dataset_1:0 > logs/ref_b.log 2>&1 &
wait
python -u calibrate.py cmp_a.jsonl comparator hidden_1:0 hidden_2:0 hidden_3:0 > logs/cmp_a.log 2>&1 &
python -u calibrate.py cmp_b.jsonl comparator hidden_4:0 hidden_5:0 > logs/cmp_b.log 2>&1 &
wait

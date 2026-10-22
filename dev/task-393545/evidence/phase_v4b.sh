#!/bin/bash
# v4 heavy phase, second pass (all 4 cores): missing reference fits (hidden_6), the fixed comparator on all 18
# datasets, then the crux controls on the shipped files + 1 replicate.
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR="$TEMP/nbc393545v4" CAL_TMP="$TEMP"
python run_calibration.py calibration_runs.jsonl 4 2 oracle comparator > logs/cal_v4_A2.log 2>&1
python run_calibration.py calibration_runs.jsonl 4 1 pooled ratio viterbi hmm frailty_naive > logs/cal_v4_B2.log 2>&1
echo "phase v4b done"

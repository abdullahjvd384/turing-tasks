#!/bin/bash
# v4 heavy phase (all 4 cores): A) the two correct estimators on the 6 shipped hidden files + 2 fresh replicates;
# B) crux controls on the shipped files + 1 replicate (the pooled fit is cached per dataset and shared).
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR="$TEMP/nbc393545v4" CAL_TMP="$TEMP"
python run_calibration.py calibration_runs.jsonl 4 2 oracle comparator > logs/cal_v4_A.log 2>&1
echo "phase A done" >> logs/cal_v4_A.log
python run_calibration.py calibration_runs.jsonl 4 1 pooled ratio viterbi hmm frailty_naive > logs/cal_v4_B.log 2>&1
echo "phase B done" >> logs/cal_v4_B.log

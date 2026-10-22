#!/bin/bash
# hidden_6 (redesigned base law) for every method, in its own data root and results file (2 workers).
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR="$TEMP/nbc393545v4" CAL_TMP="$TEMP/h6v4" ONLY_SPECS=hidden_6
mkdir -p "$TEMP/h6v4"
python run_calibration.py calibration_h6.jsonl 2 2 oracle comparator > logs/cal_h6_A.log 2>&1
python run_calibration.py calibration_h6.jsonl 2 1 pooled ratio viterbi hmm frailty_naive > logs/cal_h6_B.log 2>&1
echo "phase h6 done"

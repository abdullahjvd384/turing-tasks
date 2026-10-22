#!/bin/bash
# Phase 1 (all 4 cores): calibration of the two correct estimators on the 6 shipped hidden files + 2 fresh
# replicates each (36 fits, 4 workers). Tolerances are set from this.
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR="$TEMP/nbc393545" CAL_TMP="$TEMP"
python run_calibration.py calibration_runs.jsonl 4 2 oracle comparator > logs/phase1.log 2>&1
echo "phase1 done" >> logs/phase1.log

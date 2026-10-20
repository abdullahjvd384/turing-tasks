#!/bin/bash
# Calibration launcher (Git Bash, Windows venv), resumable: first the two correct estimators on
# replicates 0-2 (tolerance rule), then the crux controls on replicate 0.
cd /c/Users/abdul/OneDrive/Desktop/TB-tasks
E=dev/task-393445/evidence
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 NUMBA_NUM_THREADS=2 CALIB_TMP=/c/Users/abdul/sp393445/calib
CALIB_METHODS=oracle,mmpp,no_offsets,global_offset .venv/Scripts/python.exe $E/calibrate.py tasks/task-393445 $E/calibration_runs.jsonl 0 3 2
CALIB_METHODS=smoother_1p5min,smoother_1min .venv/Scripts/python.exe $E/calibrate.py tasks/task-393445 $E/calibration_runs.jsonl 0 1 2
echo CALIBRATION DONE

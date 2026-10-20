#!/bin/bash
cd /c/Users/abdul/OneDrive/Desktop/TB-tasks/dev/task-393448/evidence
until [ "$(grep -c maxA logs/calibration_a.log)" -ge 36 ]; do sleep 20; done
CALIB_METHODS=mask_lockout,session_level,mask_session,ignore_lockout,smoother_1p5min,smoother_1min PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 \
  ../../../.venv/Scripts/python.exe calibrate.py ../../../tasks/task-393448 calibration_runs.jsonl 0 3 2 > logs/calibration_b.log 2>&1

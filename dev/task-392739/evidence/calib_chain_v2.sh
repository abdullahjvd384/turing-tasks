#!/bin/bash
# Reference calibration (v2): hidden_1 (re-specified) at k = 0..3, then the other specifications at k = 1..3.
cd "$(dirname "$0")/../../.."
export PYTHONDONTWRITEBYTECODE=1
PY=.venv/Scripts/python.exe
$PY dev/task-392739/evidence/calibrate.py reference dev/task-392739/evidence/calib_reference.jsonl hidden_1 0,1,2,3
$PY dev/task-392739/evidence/calibrate.py reference dev/task-392739/evidence/calib_reference.jsonl hidden_2,hidden_3,hidden_4,hidden_5 1,2,3

#!/bin/bash
cd "$(dirname "$0")/../../.."
export MSYS_NO_PATHCONV=1 SKIP_BUILD=1 CPUSET="0,1" PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export CONTROLS_LOGS=tasks/task-381730/solution/evidence/logs
.venv/Scripts/python.exe tasks/task-381730/solution/evidence/run_controls.py tasks/task-381730 alt_hmm_coarse alt_lgcp_ar1

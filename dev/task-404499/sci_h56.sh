#!/bin/bash
# Science controls on the redesigned hidden_5 / hidden_6, two streams.
cd /c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-404499
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PY=../../.venv/Scripts/python.exe
( $PY run_science_controls.py oracle hidden_5,hidden_6 > calib/sci_oracle.log 2>&1 ) &
( for c in inar smoother_inar_w5 smoother_inar_w15 nolevel session_level; do $PY run_science_controls.py $c hidden_5,hidden_6; done > calib/sci_cheap.log 2>&1 ) &
wait
$PY run_science_controls.py merge > calib/sci_merge.log 2>&1
tail -3 calib/sci_oracle.log calib/sci_cheap.log calib/sci_merge.log

#!/bin/bash
# after the calibration queue (33 lines in calib/results.jsonl): AR-level calibration + science controls, 4 workers
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=../../../.venv/Scripts/python.exe
until [ "$(cat ../calib/results.jsonl | wc -l)" -ge 33 ]; do sleep 30; done
( cd ../calib && bash queue.sh jobs_b.txt 1 ) &
$PY ../../../tasks/task-392708/solution/evidence/run_queue.py jobs_sci.txt sci_results.jsonl 3
wait
echo CHAIN DONE

#!/bin/bash
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PY=../../../.venv/Scripts/python.exe
for n in edge_jump edge_logou edge_store; do $PY ../../../tasks/task-392708/solution/evidence/edge_specs.py edge/$n $n; done
$PY ../../../tasks/task-392708/solution/evidence/run_queue.py jobs_edge.txt edge_results.jsonl 1
echo EDGE DONE

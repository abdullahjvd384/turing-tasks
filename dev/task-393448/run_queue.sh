#!/bin/bash
# usage: PAR=8 bash dev/task-393448/run_queue.sh JOBS.txt LOG   (run from the repo root; skips jobs whose output exists)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
tr -d '\r' < "$1" | xargs -P "${PAR:-8}" -d '\n' -n 1 bash -c 'out="${0%%	*}"; cmd="${0#*	}"; [ -f "$out" ] && exit 0; $cmd' >> "$2" 2>&1
echo QUEUE DONE >> "$2"

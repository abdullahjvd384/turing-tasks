#!/bin/bash
# usage: SCRIPT=<estimator .py in ref/> bash run_queue.sh JOBS NPROC   (each line: RUN_DIR OUT_JSON [args])
cd "$(dirname "$0")"
xargs -P "$2" -L 1 bash ../ref/run_ref.sh < "$1"

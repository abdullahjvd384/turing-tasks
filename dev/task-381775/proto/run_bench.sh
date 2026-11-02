#!/bin/bash
# usage: bash run_bench.sh JOBS_FILE NPROC   (each line: args of sem.py)
cd "$(dirname "$0")"
xargs -P "$2" -L 1 bash run_one.sh < "$1"

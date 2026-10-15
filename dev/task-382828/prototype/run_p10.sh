#!/bin/bash
# usage: run_p10.sh <tag> <form> <rep0> <rep1> <n> <which>
cd /c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-382828/prototype
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 NUMBA_CACHE_DIR=C:/Users/abdul/.calib_tmp/xi382828/numba_cache
tag=$1; shift
../../../.venv/Scripts/python.exe p10.py "$@" >> /c/Users/abdul/.calib_tmp/xi382828/logs/p10_$tag.log 2>&1

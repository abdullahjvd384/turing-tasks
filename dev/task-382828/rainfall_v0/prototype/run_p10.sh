#!/bin/bash
# usage: run_p10.sh <tag> <form> <rep0> <rep1> <n> <which>   (office PC paths: repo TB-tasks, scratch .calib_tmp/xi382828)
cd /c/Users/abdul/OneDrive/Desktop/TB-tasks/dev/task-382828/prototype
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 NUMBA_CACHE_DIR=C:/Users/abdul/.calib_tmp/xi382828/numba_cache
tag=$1; shift
/c/Users/abdul/OneDrive/Desktop/TB-tasks/.venv/Scripts/python.exe p10.py "$@" >> /c/Users/abdul/.calib_tmp/xi382828/logs/p10_$tag.log 2>&1

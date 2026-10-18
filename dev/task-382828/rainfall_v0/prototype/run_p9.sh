#!/bin/bash
cd "/c/Users/abdul/OneDrive/Desktop/TB-tasks/.calib_tmp/xi382828"
export PYTHONDONTWRITEBYTECODE=1
R0=$1; R1=$2; W=$3; shift; shift; shift
for f in "$@"; do ../../.venv/Scripts/python.exe p8.py $f $R0 $R1 40000 $W >> p9_$f.log 2>&1; done

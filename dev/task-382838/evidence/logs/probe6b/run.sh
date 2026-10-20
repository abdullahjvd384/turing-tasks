#!/bin/bash
# usage: bash logs/probe6b/run.sh <label> <hidden_k> '<latency json>' <ests> [seed]
cd /c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-382838/evidence
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python real_probe.py "$@" > logs/probe6b/$1.jsonl 2>&1

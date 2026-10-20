#!/bin/bash
# usage: bash gate.sh <hidden_k> '<components>'  -> profile check + oracle/cond_aic probe for one candidate shape
cd /c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-382838/evidence
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
LAT="{\"kind\":\"lognormal_mixture\",\"params\":{\"components\":$2}}"
python cand_profile.py g${3:-}_$1 $1 "{\"latency\":$LAT}" 0.30 0.50 > logs/probe6b/g${3:-}_$1_profile.log 2>&1 &
python real_probe.py g${3:-}_$1 $1 "$LAT" cond_aic,oracle > logs/probe6b/g${3:-}_$1.jsonl 2>&1
wait
echo GATE_DONE >> logs/probe6b/g${3:-}_$1_profile.log

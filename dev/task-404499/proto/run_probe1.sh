#!/usr/bin/env bash
# Go/no-go probe 1 for #404499: two streams (at most two heavy processes), 20 sessions, six bench specs.
# Stream A: the moments reference. Stream B: the shortcuts and #381730's reference on jittered / exact times.
# PIDs are written to results/pids.txt; stop only these PIDs.
cd "$(dirname "$0")"
mkdir -p results
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
SPECS=p1,p2,p3,p4,p5,p6
nohup python probe.py results/probe1_ref.jsonl 20 ref "$SPECS" > results/probe1_ref.log 2>&1 &
echo "streamA $!" > results/pids.txt
nohup python probe.py results/probe1_short.jsonl 20 inar,sm5,sm15,jitter381730,exact381730,nolevel "$SPECS" \
  > results/probe1_short.log 2>&1 &
echo "streamB $!" >> results/pids.txt
cat results/pids.txt

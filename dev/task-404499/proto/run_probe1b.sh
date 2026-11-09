#!/usr/bin/env bash
# Go/no-go probe 1 for #404499 at full parallelism (4 streams; all cores free, author 2026-11-09).
# Streams 1-3: moments reference then the no-level variant, two specs each. Stream 4: the shortcuts and
# #381730's reference on jittered / exact times. PIDs in results/pids.txt; stop only these PIDs.
cd "$(dirname "$0")"
mkdir -p results
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
: > results/pids.txt
i=1
for pair in p1,p2 p3,p4 p5,p6; do
  nohup python probe.py results/probe1_ref.jsonl 20 ref,nolevel "$pair" > results/probe1_ref_$i.log 2>&1 &
  echo "stream$i $!" >> results/pids.txt; i=$((i+1))
done
nohup python probe.py results/probe1_short.jsonl 20 inar,sm5,sm15,jitter381730,exact381730 p1,p2,p3,p4,p5,p6 \
  > results/probe1_short.log 2>&1 &
echo "stream4 $!" >> results/pids.txt
cat results/pids.txt

#!/bin/bash
# kill-fast bench: two workers (shared laptop), jobs in jobs_bench.txt: "<tag> <script> <data> <mode>"
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PY=../../../.venv/Scripts/python.exe
mkdir -p out
run() { tag=$1; scr=$2; dat=$3; mode=$4
  [ -s out/$tag.json ] && return
  s=$(date +%s)
  if [ "$mode" = "-" ]; then $PY $scr --data-dir data/$dat --output out/$tag.json; else $PY $scr --data-dir data/$dat --output out/$tag.json --mode $mode; fi
  echo "$tag done rc=$? $(( $(date +%s) - s ))s" >> out/bench.log; }
export -f run; export PY
cat jobs_bench.txt | xargs -P 1 -L 1 bash -c 'run "$@"' _
echo ALL DONE >> out/bench.log

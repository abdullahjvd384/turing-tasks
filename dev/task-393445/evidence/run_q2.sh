#!/bin/bash
# Generic fit queue. usage: bash run_q.sh JOBS WORKERS ; JOBS lines: "<tag> <script> <data_dir> <out_json> [extra args]"
# Three attempts per fit (OneDrive sync can make a first read fail); log in <JOBS>.log
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PY="$(pwd)/../../.venv/Scripts/python.exe"
export LOG="$1.log"
one() { tag=$1; scr=$2; dat=$3; out=$4
  [ -s "$out" ] && return
  mkdir -p "$(dirname "$out")"
  for a in 1 2 3; do s=$(date +%s); "$PY" "$scr" --data-dir "$dat" --output "$out" "${@:5}" 2>>"$out.err" && break; done
  echo "$tag rc=$? $(( $(date +%s) - s ))s attempt=$a" >> "$LOG"; }
export -f one
grep -v '^#' "$1" | xargs -P "${2:-1}" -L 1 bash -c 'one "$@"' _
echo "ALL DONE" >> "$LOG"

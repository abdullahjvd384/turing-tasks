#!/bin/bash
# usage: METHODS="ref claude claude_w3600" PAR=4 bash run_m.sh OFFSET NAMES...
cd "$(dirname "$0")"
PY="../../../.venv/Scripts/python.exe"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
OFF=$1; shift
for n in "$@"; do
  d="data/${n}_o${OFF}"
  [ -f "$d/calls.csv" ] || $PY gen_hard.py "$d" "$n" "$OFF"
done
for m in ${METHODS:-ref claude}; do for n in "$@"; do echo "$m data/${n}_o${OFF}"; done; done |
xargs -P "${PAR:-4}" -L 1 bash -c '
  m=$0; d=$1; s=$(date +%s)
  case $m in
    ref) cmd="../../../tasks/task-393448/solution/estimate.py" ;;
    claude) cmd="claude_v1/estimate.py" ;;
    *) cmd="$m/estimate.py" ;;
  esac
  [ -f "$d/out_$m.json" ] && exit 0
  '"$PY"' "$cmd" --data-dir "$d" --output "$d/out_$m.json" > "$d/log_$m.txt" 2>&1
  echo "$d $m rc=$? $(( $(date +%s) - s ))s"'

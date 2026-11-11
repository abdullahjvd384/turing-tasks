#!/bin/bash
# usage: bash run_trial.sh OFFSET NAMES...   (generate, then fit reference + claude_v1, 4 jobs at a time)
cd "$(dirname "$0")"
PY="../../../.venv/Scripts/python.exe"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
OFF=$1; shift
for n in "$@"; do
  d="data/${n}_o${OFF}"
  [ -f "$d/calls.csv" ] || $PY gen_hard.py "$d" "$n" "$OFF"
done
jobs=()
for n in "$@"; do
  d="data/${n}_o${OFF}"
  jobs+=("ref $d" "claude $d")
done
printf '%s\n' "${jobs[@]}" | xargs -P "${PAR:-4}" -L 1 bash -c '
  m=$0; d=$1; s=$(date +%s)
  if [ "$m" = ref ]; then cmd="../../../tasks/task-393448/solution/estimate.py"; else cmd="claude_v1/estimate.py"; fi
  [ -f "$d/out_$m.json" ] && exit 0
  '"$PY"' "$cmd" --data-dir "$d" --output "$d/out_$m.json" > "$d/log_$m.txt" 2>&1
  echo "$d $m rc=$? $(( $(date +%s) - s ))s"'

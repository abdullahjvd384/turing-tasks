#!/bin/bash
# usage: runq.sh <jobs.txt> <valdir> [workers=1]   (Git Bash on the Windows host, repo .venv; never in the verifier)
# each job line: <estimator.py> <name> <tag> [CONTROL]
#   runs  <estimator.py> --data-dir <valdir>/d_<name> --output <valdir>/<tag>_<name>.json  (stderr -> <tag>_<name>.log)
#   with CONTROL=<CONTROL> in the environment when given (ctl_wrap.py reads it); a job whose output exists is skipped;
#   one line "<name> <seconds>s <output>" per finished job is appended to <valdir>/<tag>_lane.txt
# This is the layout collect_answers.py reads. The reference uses 2 CPUs per run (two chains): on the 4-thread laptop
# keep workers=1 while anything else is running.
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
export NUMBA_CACHE_DIR=${NUMBA_CACHE_DIR:-/tmp/nbc404510}
PY=../../../.venv/Scripts/python.exe
J=$1; V=$2; NW=${3:-1}
[ -f "$J" ] && [ -d "$V" ] || { echo "usage: runq.sh <jobs.txt> <valdir> [workers]"; exit 2; }
for k in $(seq 0 $((NW - 1))); do
  ( awk -v n=$NW -v k=$k 'NR % n == k' "$J" | while read -r mf name tg ctl; do
      [ -z "$mf" ] && continue
      out="$V/${tg}_$name.json"
      [ -s "$out" ] && continue
      s=$(date +%s)
      CONTROL=$ctl $PY "$mf" --data-dir "$V/d_$name" --output "$out" 2> "$V/${tg}_$name.log" < /dev/null
      echo "$name $(( $(date +%s) - s ))s $(cat "$out" 2>/dev/null || echo NO_OUTPUT)" >> "$V/${tg}_lane.txt"
    done ) &
done
wait

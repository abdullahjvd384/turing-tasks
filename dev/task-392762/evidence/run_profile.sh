#!/bin/bash
# Profile-likelihood scan of the scored quantities, two workers (2 numba threads each).
# usage: run_profile.sh <tag> <hidden files of worker 1, comma-separated> <hidden files of worker 2>
cd "$(dirname "$0")/../../.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 PYTHONWARNINGS=ignore
L=dev/task-392762/evidence/logs
TAG=$1
for w in 1 2; do
  files=$(echo "${@:$((w + 1)):1}" | tr ',' ' ')
  rm -f $L/profile_scored_${TAG}$w.jsonl
  python dev/task-392762/evidence/profile_scored.py tasks/task-392762 $L/profile_scored_${TAG}$w.jsonl $files \
    > $L/profile_scored_${TAG}$w.log 2>&1 &
done
wait
echo "profile scan $TAG finished"

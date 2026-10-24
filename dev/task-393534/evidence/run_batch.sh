#!/bin/bash
# usage: run_batch.sh <method> <out.jsonl> <dir>...   (one process per dataset, at most 4 at a time)
cd "$(dirname "$0")"
m=$1; out=$2; shift 2
for d in "$@"; do
  while [ $(jobs -r | wc -l) -ge 4 ]; do sleep 5; done
  (PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR=/tmp/nbc393534_$m python timed_compute.py $m "$out" "$d" > "logs/${m}_$(basename $d).log" 2>&1) &
done
wait
echo BATCH_DONE $m

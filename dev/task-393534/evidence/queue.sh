#!/bin/bash
# usage: queue.sh <maxjobs> "<method> <dataset>" ...   (results appended to logs/<method>.jsonl)
cd "$(dirname "$0")"
MAXJ=$1; shift
for job in "$@"; do
  set -- $job
  while [ $(jobs -r | wc -l) -ge $MAXJ ]; do sleep 5; done
  (PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR=/tmp/nbc393534_q_$1 python timed_compute.py $1 logs/$1.jsonl ../proto/stage/$2 > logs/$1_$2.log 2>&1) &
  sleep 2
done
wait
echo QUEUE_DONE

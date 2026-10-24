#!/bin/bash
# 4 single-thread workers over jobs.txt; each job writes out/<name>_<seed>_<method>.jsonl
cd "$(dirname "$0")"
export NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR="$(pwd)/../scratch/nbcache_q"
cat jobs.txt | xargs -P 4 -L 1 bash -c 'f=out/$0_$1_$2.jsonl; [ -s "$f" ] && grep -q "\"method\"" "$f" && exit 0; python -u sweep.py $0 $1 $2 > "$f" 2> "out/$0_$1_$2.err"; echo "done $0 $1 $2"'
echo QUEUE_DONE

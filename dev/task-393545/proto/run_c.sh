#!/bin/bash
cd "$(dirname "$0")"
export NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR="$(pwd)/../scratch/nbcache_v2"
cat jobs_c.txt | xargs -P 4 -L 1 bash -c 'out=$0; shift 0; python -u "$@" > "$out" 2> "$out.err"; echo "done $out"'
echo CBATCH_DONE

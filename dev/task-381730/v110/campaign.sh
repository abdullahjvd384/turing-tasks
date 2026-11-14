#!/bin/bash
# Replay fits for v1.1.0 (2026-11-14): STREAMS containers of the agent image (2 CPUs, 1200 MB, no network), each working
# through its own job list (jobs_<k>.txt: "METHOD DATASET" lines). Outputs -> fits/<method>/<dataset>.json, logs -> fit_<k>.log.
set -uo pipefail
export MSYS_NO_PATHCONV=1
cd "$(dirname "$0")"
run_stream() {
  k=$1; cpus=$2
  cid=$(docker create --network none --cpuset-cpus "$cpus" --cpus 2 --memory 1200m 381730-agent:local \
        bash -c 'mkdir -p /work/fits; while read m ds; do [ -z "$m" ] && continue; mkdir -p /work/fits/$m; python3 /work/runfit.py $m $ds /work/fits/$m/$ds.json || echo "FAILED $m $ds"; done < /work/jobs.txt')
  docker cp stage/. "$cid:/work"
  docker cp "jobs_$k.txt" "$cid:/work/jobs.txt"
  docker start -a "$cid" > "fit_$k.log" 2>&1
  docker cp "$cid:/work/fits/." fits/
  docker rm -f "$cid" > /dev/null
  echo "stream $k done"
}
run_stream 0 "2,3" & run_stream 1 "4,5" &
wait

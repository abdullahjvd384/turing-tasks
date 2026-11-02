#!/bin/bash
# Time the reference alone on the two largest hidden files (agent image, 2 CPUs, 4096 MB, no network).
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
REPO=${REPO:?set REPO to the repository root as seen from WSL}
OUT=$REPO/dev/task-393545/evidence/logs/final/timing.log
: > "$OUT"
for i in 1 5; do
  t0=$(date +%s)
  docker run --rm --network none --cpus 2 --memory 4096m --memory-swap 4096m \
    -v "$REPO/tasks/task-393545/solution:/solution:ro" -v "$REPO/dev/task-393545/stage/k0/hidden_$i:/d:ro" \
    synapse393545-agent:local bash -c 'python3 /solution/estimate.py --data-dir /d --output /tmp/o.json && head -c 120 /tmp/o.json' > /dev/null 2>&1
  echo "reference alone on hidden_$i ($(($(wc -l < $REPO/dev/task-393545/stage/k0/hidden_$i/spikes.csv) - 1)) spikes): exit $?, $(( $(date +%s) - t0 )) s (agent image, 2 CPUs, idle laptop)" | tee -a "$OUT"
done

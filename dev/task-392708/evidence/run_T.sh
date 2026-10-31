#!/bin/bash
# WSL launcher: solo timing of the reference on the largest hidden file (agent image, 2 CPUs, no network)
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-392708
W=$HOME/sel392708-timing; mkdir -p $W/out; chmod 777 $W/out
for f in ${FILES:-hidden_6 hidden_2}; do
  mkdir -p $W/$f; for b in calls segments storage; do cp $TASK/tests/data/$f/hidden_$b.csv $W/$f/$b.csv; done
  t0=$(date +%s)
  docker run --rm --network none --cpus 2 --memory 4096m --memory-swap 4096m -v "$TASK/solution:/s:ro" -v "$W/$f:/d:ro" -v "$W/out:/o" \
    sel392708-agent:local python3 /s/estimate.py --data-dir /d --output /o/$f.json > $W/$f.log 2>&1
  echo "timing $f: exit $? $(( $(date +%s) - t0 )) s"
done
echo "TIMING DONE"

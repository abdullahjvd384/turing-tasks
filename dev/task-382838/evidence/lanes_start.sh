#!/bin/bash
E=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-382838/evidence
docker info > /dev/null 2>&1; docker info > /dev/null 2>&1
docker build -q -t spoilage-verifier:local /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-382838/tests 2>&1 | tail -2
for spec in "$@"; do
  L=${spec%%:*}; C=${spec#*:}
  nohup bash $E/lane.sh $L ${C//,/ } > /dev/null 2>&1 &
  echo "started lane $L: $C"
done

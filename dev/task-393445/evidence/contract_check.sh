#!/bin/bash
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/TB-tasks/dev/task-393445/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/TB-tasks/tasks/task-393445
docker build -q -t taclock-verifier:local "$TASK/tests" > /dev/null && echo "image built"
docker run --rm --network none -v "$EV":/check:ro taclock-verifier:local python3 /check/contract_edge_cases.py
docker run --rm --network none -v "$EV":/check:ro taclock-verifier:local python3 /check/isolation_check.py

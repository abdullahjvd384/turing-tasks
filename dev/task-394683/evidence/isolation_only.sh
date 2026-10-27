#!/bin/bash
T=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-394683
EV=$T/solution/evidence
docker run --rm --network none -v "$EV":/check:ro transit-verifier:local python3 /check/isolation_check.py
echo ISOLATION_DONE

#!/bin/bash
T=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-392739
EV=$T/solution/evidence
docker run --rm --network none -v "$EV":/check:ro cohort-verifier:local python3 /check/isolation_check.py
echo ISOLATION_DONE

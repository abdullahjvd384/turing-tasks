#!/bin/bash
T=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-404488
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-404488/evidence
echo "== OLD verifier (image before the fix) with the new isolation cases"
docker run --rm --network none -v "$T/tests/isolation_check.py:/iso_new.py:ro" pair-verifier:local python3 /iso_new.py 2>&1 | grep -E "^(late_|ok |ALL|SOME)" | cut -c1-170 | tee $EV/logs/final/isolation_old_verifier.log
echo "== rebuild"
docker build -q -t pair-verifier:local "$T/tests" > /dev/null && echo rebuilt
bash $EV/final_validation.sh C

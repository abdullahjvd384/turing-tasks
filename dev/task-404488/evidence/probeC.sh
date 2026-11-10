#!/bin/bash
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-404488/evidence
T=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-404488
echo "== deliverable with the runner's uid: read-only after _expose_estimator" > $EV/logs/final/readonly_probe.log
docker run --rm --network none -v "$T/solution/evidence/probe_readonly.py:/probe_readonly.py:ro" pair-verifier:local python3 /probe_readonly.py >> $EV/logs/final/readonly_probe.log 2>&1
echo "probe exit $?" >> $EV/logs/final/readonly_probe.log
bash $EV/final_validation.sh C

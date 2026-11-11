#!/bin/bash
# Final re-run after the estimate.py docstring fix: stream A (offline oracle + five verifier runs on the new artifact)
# and stream C (the two correct alternatives live + the four controls added after the pre-upload review), in parallel.
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-404404/evidence
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
bash $EV/final_validation.sh A > $EV/logs/final/streamA.log 2>&1 &
sleep 30
CONTROLS_LIST="alt_mmpp alt_ar thresh3 thresh5 indeptied indepthresh2" bash $EV/final_validation.sh C > $EV/logs/final/streamC.log 2>&1 &
wait
echo "ALL STREAMS DONE $(date)"

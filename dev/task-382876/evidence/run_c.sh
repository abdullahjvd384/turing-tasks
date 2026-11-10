#!/bin/bash
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-382876/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-382876
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
cp $TASK/solution/evidence/final_validation.sh $EV/final_validation.sh
t0=$(date +%s)
CONTROLS_LIST="alt_ar" bash $EV/final_validation.sh C > $EV/logs/final/streamC.log 2>&1
echo "STREAM C DONE $(( $(date +%s) - t0 )) s"

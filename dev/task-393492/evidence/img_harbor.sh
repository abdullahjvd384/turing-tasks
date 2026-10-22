#!/bin/bash
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393492/evidence
bash $EV/image_checks.sh > $EV/logs/image_checks.log 2>&1
bash $EV/harbor.sh > $EV/logs/harbor_final.log 2>&1
echo "img+harbor done"

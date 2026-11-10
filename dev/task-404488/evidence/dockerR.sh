#!/bin/bash
# waits for the oracle artifact of stream A, then verifier runs 4 and 5
until grep -q "offline oracle: exit 0" /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-404488/evidence/logs/final/offline_oracle.log 2>/dev/null; do sleep 20; done
bash /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-404488/evidence/final_validation.sh R 4 5

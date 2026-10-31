#!/bin/bash
# WSL launcher: stream A of the final validation (copies the shipped evidence scripts next to the stored answers)
export EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-392708/evidence TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-392708
mkdir -p ~/hawkes-runs && cd ~/hawkes-runs
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-392708/evidence
cp /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-392708/solution/evidence/*.py /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-392708/solution/evidence/*.json /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-392708/solution/evidence/final_validation.sh "$EV/"
DET_RUNS="1 2 3" bash "$EV/final_validation.sh" A

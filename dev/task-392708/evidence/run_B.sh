#!/bin/bash
# WSL launcher: stream B of the final validation (copies the shipped evidence scripts next to the stored answers)
export EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-392708/evidence TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-392708
mkdir -p ~/hawkes-runs && cd ~/hawkes-runs
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-392708/evidence
cp /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-392708/solution/evidence/*.py /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-392708/solution/evidence/*.json /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-392708/solution/evidence/final_validation.sh "$EV/"
bash "$EV/final_validation.sh" B && DET_RUNS="4 5" bash "$EV/final_validation.sh" D

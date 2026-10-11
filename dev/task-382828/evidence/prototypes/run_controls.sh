#!/bin/bash
R=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks
for i in 1 2 3; do timeout 60 docker info >/dev/null 2>&1 && break; done
cd ~ && python3 $R/dev/task-382828/evidence/run_controls.py $R/tasks/task-382828 "$@"

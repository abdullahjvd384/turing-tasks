#!/bin/bash
# Stop this task's control runs only: never touch other sessions' containers.
pkill -f "python3 run_controls.py /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393474" ; sleep 1
docker ps -q --filter ancestor=rlerr-verifier:local | xargs -r docker kill > /dev/null
echo "containers=$(docker ps -q --filter ancestor=rlerr-verifier:local | wc -l)"

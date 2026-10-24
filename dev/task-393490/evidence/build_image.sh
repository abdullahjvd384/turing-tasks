#!/bin/bash
set -u
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393490
for i in 1 2 3; do docker info >/dev/null 2>&1 && break; sleep 5; done
docker build -q -t force-verifier:local "$TASK/tests" && echo BUILD_OK

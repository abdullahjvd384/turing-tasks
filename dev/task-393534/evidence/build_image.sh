#!/bin/bash
set -u
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393534
for i in 1 2 3; do docker info >/dev/null 2>&1 && break; sleep 5; done
docker build -q -t queue-verifier:local "$TASK/tests" && echo BUILD_OK
docker build -q -t queue-agent:local "$TASK/environment" && echo BUILD_AGENT_OK

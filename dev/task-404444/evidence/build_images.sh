#!/bin/bash
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-404444
docker build -q -t motiv404444-agent:local "$TASK/environment" && docker build -q -t motiv404444-verifier:local "$TASK/tests" && echo BUILD OK

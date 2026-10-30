#!/bin/bash
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
T=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393448
docker build -q -t bpalarm-agent:local "$T/environment" && docker build -q -t bpalarm-verifier:local "$T/tests" && echo BUILD_OK

#!/bin/bash
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
cd /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393474
docker build -q -t sal-agent:local environment && echo AGENT_OK

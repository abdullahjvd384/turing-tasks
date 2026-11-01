#!/bin/bash
# Build the TEMPORARY images from the staged copy (mechanics tests only).
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
ST=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-381774/infra/stage/task
docker build -q -t unrec381774-agent:tmp "$ST/environment" && echo agent built
docker build -q -t unrec381774-verifier:tmp "$ST/tests" && echo verifier built

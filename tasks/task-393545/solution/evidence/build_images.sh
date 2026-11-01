#!/bin/bash
REPO=${REPO:?set REPO to the repository root as seen from WSL}
# Build the agent and verifier images of #393545 (WSL, Docker Desktop integration).
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
TASK=$REPO/tasks/task-393545
docker build -q -t synapse393545-agent:local "$TASK/environment" && echo "agent image built"
docker build -q -t synapse393545-verifier:local "$TASK/tests" && echo "verifier image built"
docker run --rm --network none synapse393545-agent:local bash -c 'ls /root /root/data /root/estimator; ls -R /root | grep -ciE "truth|hidden|solution" ; true'

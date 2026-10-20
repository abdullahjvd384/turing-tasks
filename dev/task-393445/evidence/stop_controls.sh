#!/bin/bash
# Stop the control runner and its verifier containers (Harbor's containers are left alone).
pgrep -f "python3 run_controls.py" | xargs -r kill
sleep 1
docker ps --filter ancestor=taclock-verifier:local -q | xargs -r docker kill
sleep 1
echo "runners left: $(pgrep -fc 'python3 run_controls.py')"
docker ps --format '{{.Image}} {{.Status}}'

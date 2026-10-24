#!/bin/bash
# Regeneration (byte for byte) and exit-path isolation inside the verifier image.
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393534/evidence
echo "== regeneration"
docker run --rm --network none queue-verifier:local bash -c "mkdir -p /tmp/regen/tests /tmp/regen/environment && cd /tmp && python3 /tests/generate_data.py /tmp/regen >/dev/null && diff -r /tmp/regen/tests/data /tests/data && echo REGEN_IDENTICAL; sha256sum /tests/data/ground_truth.json /tests/data/hidden_*/hidden_tickets.csv"
echo "== dev data regeneration"
docker run --rm --network none -v /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393534/environment/data:/devdata:ro queue-verifier:local bash -c "mkdir -p /tmp/regen/tests/data /tmp/regen/environment && cd /tmp && python3 /tests/generate_data.py /tmp/regen >/dev/null && diff -r /tmp/regen/environment/data /devdata && echo DEV_REGEN_IDENTICAL"
echo "== isolation"
docker run --rm --network none -v "$EV":/check:ro queue-verifier:local python3 /check/isolation_check.py

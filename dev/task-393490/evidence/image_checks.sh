#!/bin/bash
# Regeneration (byte for byte, hidden and development data) and exit-path isolation inside the verifier image.
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393490/evidence
ENVDATA=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393490/environment/data
echo "== regeneration"
docker run --rm --network none -v "$ENVDATA":/envdata:ro force-verifier:local bash -c "mkdir -p /tmp/regen/tests /tmp/regen/environment && cd /tmp && python3 /tests/generate_data.py /tmp/regen >/dev/null && diff -r /tmp/regen/tests/data /tests/data && echo REGEN_HIDDEN_IDENTICAL && diff -r /tmp/regen/environment/data /envdata && echo REGEN_DEV_IDENTICAL; sha256sum /tests/data/ground_truth.json"
echo "== isolation"
docker run --rm --network none -v "$EV":/check:ro force-verifier:local python3 /check/isolation_check.py

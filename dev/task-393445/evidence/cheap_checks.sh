#!/bin/bash
# Build the verifier image, check byte-for-byte regeneration and exit-path isolation (run from WSL).
set -u
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/TB-tasks/tasks/task-393445
EV=/mnt/c/Users/abdul/OneDrive/Desktop/TB-tasks/dev/task-393445/evidence
docker build -q -t taclock-verifier:local "$TASK/tests" && echo "image built"
echo "== regeneration"
docker run --rm --network none taclock-verifier:local bash -c 'cd /tmp && PYTHONDONTWRITEBYTECODE=1 python3 /tests/generate_data.py /tmp/regen > /dev/null && diff -r /tmp/regen/tests/data /tests/data && echo "REGEN IDENTICAL" && sha256sum /tests/data/ground_truth.json'
echo "== isolation"
docker run --rm --network none -v "$EV":/check:ro taclock-verifier:local python3 /check/isolation_check.py
echo "cheap checks done"

#!/bin/bash
# Regeneration (byte for byte) and exit-path isolation inside the verifier image.
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393534/evidence
echo "== regeneration"
docker run --rm --network none smfret-verifier:local bash -c "mkdir -p /tmp/regen/tests /tmp/regen/environment && cd /tmp && python3 /tests/generate_data.py /tmp/regen >/dev/null && diff -r /tmp/regen/tests/data /tests/data && echo REGEN_IDENTICAL; sha256sum /tests/data/ground_truth.json"
echo "== isolation"
docker run --rm --network none -v "$EV":/check:ro smfret-verifier:local python3 /check/isolation_check.py

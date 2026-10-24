#!/bin/bash
# Regeneration (byte for byte) and exit-path isolation inside the verifier image.
set -u
T=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393545
EV=$T/solution/evidence
echo "== regeneration of every hidden file, the truth and the development data (inside the verifier image)"
docker run --rm --network none -v "$T/environment/data":/devdata:ro fleet-verifier:local bash -c "mkdir -p /tmp/regen/tests/data /tmp/regen/environment/data && python3 /tests/generate_data.py --task-dir /tmp/regen >/dev/null && diff -r /tmp/regen/tests/data /tests/data --exclude='*.py' --exclude='Dockerfile' --exclude='test.sh' && echo HIDDEN_REGEN_IDENTICAL && diff -r /tmp/regen/environment/data /devdata && echo DEV_REGEN_IDENTICAL; sha256sum /tests/data/ground_truth.json /tests/data/hidden_*/hidden_log.csv"
echo "== isolation"
docker run --rm --network none -v "$EV":/check:ro fleet-verifier:local python3 /check/isolation_check.py

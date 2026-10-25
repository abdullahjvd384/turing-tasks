#!/bin/bash
# Regeneration (byte for byte) and exit-path isolation inside the verifier image.
set -u
T=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393490
EV=$T/solution/evidence
echo "== regeneration of every hidden file, the truth and the development data (inside the verifier image)"
docker run --rm --network none -v "$T/environment/data":/devdata:ro mfpt-verifier:local bash -c "mkdir -p /tmp/r/env /tmp/r/tests && python3 /tests/generate_data.py --env-out /tmp/r/env --tests-out /tmp/r/tests >/dev/null && diff -r /tmp/r/tests /tests/data && echo HIDDEN_REGEN_IDENTICAL && diff -r /tmp/r/env /devdata && echo DEV_REGEN_IDENTICAL; sha256sum /tests/data/ground_truth.json /tests/data/hidden_*/hidden_frames.csv"
echo "== isolation"
docker run --rm --network none -v "$EV":/check:ro mfpt-verifier:local python3 /check/isolation_check.py

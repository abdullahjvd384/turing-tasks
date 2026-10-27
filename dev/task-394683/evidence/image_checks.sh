#!/bin/bash
# Regeneration (byte for byte) and exit-path isolation inside the verifier image.
set -u
T=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-394683
EV=$T/solution/evidence
for i in 1 2 3; do docker info >/dev/null 2>&1 && break; sleep 5; done
docker build -q -t transit-verifier:local "$T/tests" >/dev/null && echo BUILD_OK
echo "== regeneration of every hidden dataset, the truth and the development datasets (inside the verifier image)"
docker run --rm --network none -v "$T/environment/data":/devdata:ro transit-verifier:local bash -c "mkdir -p /tmp/r/env /tmp/r/tests && OPENBLAS_NUM_THREADS=1 python3 /tests/generate_data.py --env-out /tmp/r/env --tests-out /tmp/r/tests >/dev/null && diff -r /tmp/r/tests /tests/data && echo HIDDEN_REGEN_IDENTICAL && diff -r /tmp/r/env /devdata && echo DEV_REGEN_IDENTICAL; sha256sum /tests/data/ground_truth.json /tests/data/hidden_*/hidden_arrivals.csv"
echo "== isolation"
docker run --rm --network none -v "$EV":/check:ro transit-verifier:local python3 /check/isolation_check.py
echo IMAGE_CHECKS_DONE

#!/bin/bash
T=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-394683
echo "== regeneration of every hidden dataset, the truth and the development datasets (inside the verifier image, $(date -u +%Y-%m-%dT%H:%MZ))"
docker run --rm --network none -v "$T/environment/data":/devdata:ro transit-verifier:local bash -c "mkdir -p /tmp/r/env /tmp/r/tests && OPENBLAS_NUM_THREADS=1 python3 /tests/generate_data.py --env-out /tmp/r/env --tests-out /tmp/r/tests >/dev/null && diff -r /tmp/r/tests /tests/data && echo HIDDEN_REGEN_IDENTICAL && diff -r /tmp/r/env /devdata && echo DEV_REGEN_IDENTICAL; sha256sum /tests/data/ground_truth.json /tests/data/hidden_*/hidden_arrivals.csv"
echo REGEN_DONE

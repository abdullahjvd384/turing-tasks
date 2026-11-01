#!/bin/bash
# Rebuild the verifier image and check byte-identical regeneration of every data file inside it.
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393545
OUT=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393545/evidence/logs/final
docker build -q -t synapse393545-verifier:local "$TASK/tests" > /dev/null || exit 1
docker run --rm --network none -v "$TASK/environment/data:/devdata:ro" synapse393545-verifier:local bash -c '
python3 /tests/generate_data.py /tmp/regen > /dev/null || exit 3
diff -r /tmp/regen/tests/data /tests/data && echo "hidden files and ground_truth.json: identical"
diff -r /tmp/regen/environment/data /devdata && echo "development files: identical"
sha256sum /tests/data/ground_truth.json' 2>&1 | tee "$OUT/regeneration.log"

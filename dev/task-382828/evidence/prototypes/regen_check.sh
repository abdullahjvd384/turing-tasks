#!/bin/bash
set -e
R=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks
T=$R/tasks/task-382828
docker info >/dev/null 2>&1 || docker info >/dev/null
docker build -q -t tf-verifier:local "$T/tests" | tail -1
OUT=$(mktemp -d); chmod 777 $OUT
docker run --rm --network none -v "$R/dev/task-382828/provenance:/gen:ro" -v "$OUT:/out" tf-verifier:local \
  bash -c "mkdir -p /tmp/gen && cp /gen/generate_data.py /tmp/gen/ && python3 /tmp/gen/generate_data.py /out && chmod -R a+rwX /out"
echo "--- hidden diff"
for f in $(cd $T/tests/data && find . -type f | sort); do cmp -s "$T/tests/data/$f" "$OUT/tests/data/$f" && echo "same $f" || echo "DIFF $f"; done
echo "--- dev diff"
for f in $(cd $T/environment/data && find . -type f | sort); do cmp -s "$T/environment/data/$f" "$OUT/environment/data/$f" && echo "same $f" || echo "DIFF $f"; done
sha256sum $T/tests/data/ground_truth.json $OUT/tests/data/ground_truth.json
echo "OUT=$OUT"

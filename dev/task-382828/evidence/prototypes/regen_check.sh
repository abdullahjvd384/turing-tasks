#!/bin/bash
# Byte check: regenerate every data file with the generator inside the verifier image and compare
# with the files in the task folder. Run from WSL; the repository root is taken from this
# script's location, so it works on any machine.
set -e
R=$(cd "$(dirname "$(readlink -f "$0")")/../../../.." && pwd)
T=$R/tasks/task-382828
for i in 1 2 3; do timeout 60 docker info >/dev/null 2>&1 && break; done
( while true; do sleep 20; echo "... working $(date +%T)"; done ) & HB=$!
trap 'kill $HB 2>/dev/null' EXIT
docker build -q -t tf-verifier:local "$T/tests" | tail -1
OUT=$(mktemp -d); chmod 777 $OUT
docker run --rm --network none -v "$R/dev/task-382828/provenance:/gen:ro" -v "$OUT:/out" tf-verifier:local \
  bash -c "mkdir -p /tmp/gen && cp /gen/generate_data.py /tmp/gen/ && python3 /tmp/gen/generate_data.py /out && chmod -R a+rwX /out"
echo "--- hidden diff"
for f in $(cd $T/tests/data && find . -type f | sort); do cmp -s "$T/tests/data/$f" "$OUT/tests/data/$f" && echo "same $f" || echo "DIFF $f"; done
echo "--- dev diff"
for f in $(cd $T/environment/data && find . -type f | sort); do cmp -s "$T/environment/data/$f" "$OUT/environment/data/$f" && echo "same $f" || echo "DIFF $f"; done
echo "--- generator copy in tests/"
cmp -s "$R/dev/task-382828/provenance/generate_data.py" "$T/tests/generate_data.py" && echo "same generate_data.py" || echo "DIFF generate_data.py"
sha256sum $T/tests/data/ground_truth.json $OUT/tests/data/ground_truth.json
echo "OUT=$OUT"

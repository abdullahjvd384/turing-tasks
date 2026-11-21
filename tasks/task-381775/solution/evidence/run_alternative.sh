#!/bin/bash
# Grade one correct alternative (or the sensitivity check) LIVE with the real verifier image, exactly like a submission: the alternative file
# is installed as /root/estimator/estimate.py of a fresh verifier container (2 CPUs, 4096 MB, no network, as
# task.toml [verifier.environment]), tests/test.sh runs the six hidden datasets under the stated per-run limits, and
# the verifier's logs (reward.txt, diagnostics.json, run_times.json, ctrf.json) are copied out.
# This is how alternatives_results.json and logs/independent, logs/ou_level, logs/fine_variant were produced (the repository's
# control harness runs the same docker create / cp / start sequence for every control).
#
# usage: bash run_alternative.sh TASK_DIR grid_comparator.py|ou_level.py|fine_variant.py OUT_DIR
#   OUT_DIR must not exist (this script never deletes or overwrites host files it did not create).
set -euo pipefail
TASK=$1; ALT=$2; OUT=$3
IMAGE=${VERIFIER_IMAGE:-remed381775-verifier:local}
if [ -e "$OUT" ]; then echo "refusing: $OUT exists" >&2; exit 2; fi
docker build -q -t "$IMAGE" "$TASK/tests" > /dev/null
STAGE=$(mktemp -d)
cp "$TASK/solution/evidence/$ALT" "$STAGE/estimate.py"
CID=$(docker create --network none --cpus 2 --memory 4096m --memory-swap 4096m "$IMAGE" bash /tests/test.sh)
docker cp "$STAGE/." "$CID:/root/estimator"
rm -f "$STAGE/estimate.py"; rmdir "$STAGE"
start=$(date +%s)
docker start -a "$CID" | grep -E "^(PASSED|FAILED|ERROR)|passed|failed" || true
mkdir -p "$OUT"
docker cp "$CID:/logs/verifier/." "$OUT/"
docker rm -f "$CID" > /dev/null
echo "$ALT: reward $(cat "$OUT/reward.txt"), session $(( $(date +%s) - start )) s"
cat "$OUT/run_times.json"

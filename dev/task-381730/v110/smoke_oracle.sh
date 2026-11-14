#!/bin/bash
# v1.1.0 smoke check (2026-11-14): fresh builds of both images, offline oracle run in the agent image,
# one grading of that artifact by the ported verifier (2 CPUs, 4096 MB, no network). No bind mounts.
set -euo pipefail
export MSYS_NO_PATHCONV=1
cd "$(dirname "$0")/../../.."
T=tasks/task-381730; OUT=dev/task-381730/v110/smoke
rm -rf "$OUT"; mkdir -p "$OUT"
date -u +"build start %FT%TZ"
docker build --no-cache --pull -q -t 381730-agent:local "$T/environment" > "$OUT/agent_image_id.txt"
docker build --no-cache --pull -q -t 381730-verifier:local "$T/tests" > "$OUT/verifier_image_id.txt"
date -u +"build done %FT%TZ"
cid=$(docker create --network none --cpus 2 --memory 4096m 381730-agent:local bash -c "bash /solution/solve.sh")
docker cp "$T/solution" "$cid:/solution"
t0=$(date +%s); docker start -a "$cid" > "$OUT/solve_stdout.txt" 2>&1; echo "solve exit $(docker inspect -f '{{.State.ExitCode}}' $cid) in $(( $(date +%s)-t0 )) s"
docker cp "$cid:/root/estimator" "$OUT/oracle_artifact"; docker rm -f "$cid" >/dev/null
ls -la "$OUT/oracle_artifact"
vid=$(docker create --network none --cpus 2 --memory 4096m --memory-swap 4096m 381730-verifier:local bash /tests/test.sh)
docker cp "$OUT/oracle_artifact/." "$vid:/root/estimator"
t0=$(date +%s); set +e; docker start -a "$vid" > "$OUT/verifier_stdout.txt" 2>&1; set -e
echo "verifier exit $(docker inspect -f '{{.State.ExitCode}}' $vid) in $(( $(date +%s)-t0 )) s"
docker cp "$vid:/logs/verifier/." "$OUT/logs"; docker rm -f "$vid" >/dev/null
echo "reward $(cat $OUT/logs/reward.txt)"; ls "$OUT/logs"
tail -40 "$OUT/verifier_stdout.txt"

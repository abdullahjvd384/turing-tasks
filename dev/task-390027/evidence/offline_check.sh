#!/bin/bash
# Offline oracle check (inside WSL Ubuntu-24.04): build of environment/, leak check, then
# solve.sh in the agent image with no network and the agent's resources (2 CPUs, 4096 MB).
# Also: reproduce the hidden data and ground truth inside the verifier image, byte for byte.
set -uo pipefail
REPO=$(cd "$(dirname "$(readlink -f "$0")")/../../.." && pwd)   # repo root on any machine
TASK=$REPO/tasks/task-390027
IMG=hawkes-shared-agent:offline
docker info > /dev/null 2>&1 || docker info > /dev/null 2>&1 || true
echo "== build"
t0=$(date +%s)
docker build -q -t $IMG "$TASK/environment" || exit 1
echo "build seconds: $(( $(date +%s) - t0 ))"
echo "== leak check"
docker run --rm --network none $IMG bash -c '
echo "estimator entries before solve: $(ls -A /root/estimator | wc -l)";
echo "data: $(ls /root/data | tr "\n" " ")";
find / -xdev \( -name "solve*" -o -name "ground_truth*" -o -name "hidden_*" -o -name "generate_data*" -o -name "dev_truth*" \) \
  -not -path "/usr/local/lib/python3.11/*" -not -path "/proc/*" -not -path "/sys/*" 2>/dev/null | sed "s/^/found: /"
echo "leak check done"'
echo "== solve.sh, --network none"
t0=$(date +%s)
docker run --rm --network none --cpus 2 --memory 4096m --memory-swap 4096m \
  -v "$TASK/solution:/solution:ro" $IMG bash /solution/solve.sh
echo "solve exit: $?  seconds: $(( $(date +%s) - t0 ))"
echo "== regeneration inside the verifier image"
docker build -q -t hawkes-shared-verifier:local "$TASK/tests" > /dev/null || exit 1
docker run --rm --network none hawkes-shared-verifier:local bash -c '
python3 /tests/generate_data.py /tmp/regen > /dev/null && cd /tmp/regen/tests/data &&
for d in hidden_*; do for f in events sessions outages; do
  cmp -s $d/hidden_$f.csv /tests/data/$d/hidden_$f.csv && echo "same $d/hidden_$f.csv" || echo "DIFF $d/hidden_$f.csv"; done; done;
cmp -s ground_truth.json /tests/data/ground_truth.json && echo "same ground_truth.json" || echo "DIFF ground_truth.json";
sha256sum /tests/data/ground_truth.json; python3 -c "import numpy; print(\"numpy\", numpy.__version__)"'

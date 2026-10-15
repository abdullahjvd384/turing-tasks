#!/bin/bash
# Offline oracle check (inside WSL Ubuntu-24.04): clean --no-cache build of environment/, then
# solve.sh in the agent image with no network and the agent's resources (2 CPUs, 4 GB).
set -uo pipefail
REPO=$(cd "$(dirname "$(readlink -f "$0")")/../../.." && pwd)   # repo root on any machine
TASK=$REPO/tasks/task-381775
IMG=selpub-agent:offline
docker info > /dev/null 2>&1 || docker info > /dev/null 2>&1 || true
echo "== build --no-cache"
t0=$(date +%s)
docker build --no-cache -q -t $IMG "$TASK/environment" || exit 1
echo "build seconds: $(( $(date +%s) - t0 ))"
echo "== leak check"
docker run --rm --network none $IMG bash -c '
echo "estimator entries before solve: $(ls -A /root/estimator | wc -l)";
echo "data: $(ls /root/data | tr "\n" " ")";
find / -xdev \( -name "solve*" -o -name "ground_truth*" -o -name "hidden_*" -o -name "generate_data*" \) \
  -not -path "/usr/local/lib/python3.11/*" -not -path "/proc/*" -not -path "/sys/*" 2>/dev/null | sed "s/^/found: /"
echo "leak check done"'
echo "== solve.sh, --network none"
t0=$(date +%s)
docker run --rm --network none --cpus 2 --memory 4096m --memory-swap 4096m \
  -v "$TASK/solution:/solution:ro" $IMG bash /solution/solve.sh
echo "solve exit: $?  seconds: $(( $(date +%s) - t0 ))"

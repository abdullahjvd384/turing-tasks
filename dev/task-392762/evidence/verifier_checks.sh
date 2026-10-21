#!/bin/bash
# Checks of the verifier and both images (inside WSL Ubuntu-24.04), re-run after every verifier change:
#   1. exit-path isolation (isolation_check.py: the verifier's own _run on every exit path)
#   2. network block with the verifier container ONLY on Docker's default bridge (internet reachable):
#      network_probe_estimator.py as the submission; test_graded_offline must pass, and so must
#      test_package_allowlist (the probe imports only allowed packages)
#   3. offline oracle check + regeneration (offline_check.sh)
# Logs: dev/task-392762/evidence/logs/{isolation_check,network_block_check,offline_check}.log
set -uo pipefail
EV=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
TASK=$(cd "$EV/../../../tasks/task-392762" && pwd)
L=$EV/logs
docker info > /dev/null 2>&1 || docker info > /dev/null 2>&1 || true
docker build -q -t stops-verifier:local "$TASK/tests" > /dev/null || exit 1

echo "== isolation"
docker run --rm --network none -v "$EV:/check:ro" stops-verifier:local python3 /check/isolation_check.py \
  > "$L/isolation_check.log" 2>&1
echo "isolation_check exit: $?" | tee -a "$L/isolation_check.log"

echo "== network block (internet reachable from the container)"
W=$(mktemp -d); mkdir -p "$W/est" "$W/logs"; chmod 777 "$W/logs"
cp "$EV/network_probe_estimator.py" "$W/est/estimate.py"
{
  echo "# network block check, $(date -u +%FT%TZ): verifier WITH network (docker default bridge, internet reachable from the container)"
  echo "# estimator = network_probe_estimator.py (tries AF_INET/AF_INET6/AF_UNIX sockets, an HTTPS request, numba parallel; exits 1)"
  docker run --rm -v "$W/est:/root/estimator:ro" -v "$W/logs:/logs/verifier" stops-verifier:local bash -c '
    bash /tests/test.sh > /tmp/out.txt 2>&1; echo "test.sh exit status: $?"
    grep -E "^(PASSED|FAILED) tests/test_state.py::test_(graded_offline|package_allowlist)" /tmp/out.txt
    python3 -c "import socket; socket.create_connection((\"1.1.1.1\", 443), timeout=5); print(\"container itself: 1.1.1.1:443 reachable\")" \
      || echo "container itself: NO internet (check is void)"
    tail -1 /tmp/out.txt'
  echo "reward.txt: $(cat "$W/logs/reward.txt" 2>/dev/null || echo missing)"
} > "$L/network_block_check.log" 2>&1
cat "$L/network_block_check.log"
rm -rf "$W"

echo "== offline oracle check + regeneration"
bash "$EV/offline_check.sh" > "$L/offline_check.log" 2>&1
tail -12 "$L/offline_check.log"

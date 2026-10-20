#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier

# The submitted estimator runs as the unprivileged user "runner". Harbor creates the log
# directory world-writable and reads reward.json before reward.txt, so lock the directory and
# clear anything already in it before any submitted code runs.
chown root:root /logs/verifier 2>/dev/null || true
chmod 0755 /logs/verifier 2>/dev/null || true
rm -rf /logs/verifier/reward.json /logs/verifier/reward.txt /logs/verifier/ctrf.json

set +e
pytest -rA --ctrf /logs/verifier/ctrf.json /tests/test_state.py
status=$?
set -e

# Every runner process has been killed by now. Discard anything planted at the reward paths
# (files, directories or symlinks) before writing the only reward, from this script.
rm -rf /logs/verifier/reward.json /logs/verifier/reward.txt

case "$status" in
    0) echo 1 > /logs/verifier/reward.txt ;;    # every check passed
    1) echo 0 > /logs/verifier/reward.txt ;;    # the tests ran and at least one check failed
    *)
        # collection error, internal error, interrupted run or usage error: a verifier fault,
        # not a failed solution. Write no reward and fail loudly.
        echo "verifier error: pytest exited with status $status; no reward written" >&2
        exit "$status"
        ;;
esac

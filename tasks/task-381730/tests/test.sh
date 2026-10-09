#!/bin/bash
set -euo pipefail
LOGS=/logs/verifier
mkdir -p "$LOGS"

# The submitted estimator runs as the unprivileged user "runner". Harbor creates the log
# directory world-writable and reads reward.json before reward.txt, so lock the directory and
# clear anything already in it before any submitted code runs.
chown root:root "$LOGS" 2>/dev/null || true
chmod 0755 "$LOGS" 2>/dev/null || true
rm -rf "$LOGS/reward.json" "$LOGS/reward.txt" "$LOGS/ctrf.json"

set +e
pytest --ctrf "$LOGS/ctrf.json" /tests/test_state.py -rA
status=$?
set -e

# Every runner process has been killed by now. Discard anything planted at the reward paths
# (files, directories or symlinks) before writing the only reward, from this script.
rm -rf "$LOGS/reward.json" "$LOGS/reward.txt"

case "$status" in
    0) echo 1 > "$LOGS/reward.txt" ;;    # every check passed
    1) echo 0 > "$LOGS/reward.txt" ;;    # the tests ran and at least one check failed
    *)
        # collection error, internal error, interrupted run or usage error: a verifier fault,
        # not a failed solution. Write no reward and fail loudly.
        echo "verifier error: pytest exited with status $status; no reward written" >&2
        exit "$status"
        ;;
esac

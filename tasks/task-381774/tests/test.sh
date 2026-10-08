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

if pytest --ctrf "$LOGS/ctrf.json" /tests/test_state.py -rA; then
    reward=1
else
    reward=0
fi

# Every runner process has been killed by now. Discard anything planted at the reward paths
# (files, directories or symlinks) and write the only reward, from this script.
rm -rf "$LOGS/reward.json" "$LOGS/reward.txt"
echo "$reward" > "$LOGS/reward.txt"

#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier

# The submitted estimator runs as the unprivileged user "runner". Harbor creates the log
# directory world-writable and reads reward.json before reward.txt. Before any submitted code
# runs, make the directory root-only (owner root, mode 0700: the runner can neither list, read,
# write nor traverse it) and clear anything already in it. It stays root-only for the whole of
# pytest, i.e. while any submitted code can run (tests/test_state.py, _lock_reward_dir, does the
# same before the first run).
chown root:root /logs/verifier 2>/dev/null || true    # owner and mode are asserted by _lock_reward_dir
chmod 0700 /logs/verifier
rm -rf /logs/verifier/reward.json /logs/verifier/reward.txt /logs/verifier/ctrf.json

set +e
pytest -rA --ctrf /logs/verifier/ctrf.json /tests/test_state.py
status=$?
set -e

# pytest kills every runner process after each run; make sure none is left (the image has no
# pkill), so that no submitted code is alive when the directory is reopened below.
python3 - <<'PY'
import os, pwd, signal, time
uid = pwd.getpwnam("runner").pw_uid
for _ in range(5):
    found = False
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/status") as fh:
                fields = dict(line.split(":", 1) for line in fh if ":" in line)
            if fields["State"].split()[0] != "Z" and any(int(u) == uid for u in fields["Uid"].split()):
                found = True
                os.kill(int(pid), signal.SIGKILL)
        except (OSError, KeyError, IndexError, ValueError):
            pass
    if not found:
        break
    time.sleep(0.2)
PY

# No submitted code is running any more. Discard anything planted at the reward paths (files,
# directories or symlinks), then reopen the directory for reading only (still owned by root and
# writable by root alone) so that Harbor can collect the reward, and write the only reward.
rm -rf /logs/verifier/reward.json /logs/verifier/reward.txt
chmod 0755 /logs/verifier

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

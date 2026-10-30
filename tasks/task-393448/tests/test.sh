#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier

# Protected zero, first of all: before anything else can fail and before any submitted code runs,
# drop whatever is at the reward paths and write reward 0 as root. From here on reward.txt is never
# deleted, only overwritten in place, so it always exists and holds 0 until the single final write.
# If anything ends this script early (an error under set -e, a signal, the verifier's own time
# limit), the EXIT trap below keeps the zero; after SIGKILL the zero written here is still there.
rm -rf /logs/verifier/reward.json /logs/verifier/reward.txt /logs/verifier/ctrf.json /logs/verifier/diagnostics.json
echo 0 > /logs/verifier/reward.txt

kill_runner() {
    # The tests kill every runner process after each run; make sure none is left (the image has no
    # pkill), so that no submitted code is alive when the directory is reopened.
    python3 - <<'PY' || true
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
}

PYTEST_PID=
on_abort() {
    # Any exit before the final write: stop the test session and the runner, keep the protected zero,
    # reopen the directory for reading only. Every step is allowed to fail without skipping the rest.
    if [ -n "$PYTEST_PID" ]; then kill -TERM "$PYTEST_PID" 2>/dev/null || true; fi
    kill_runner
    rm -rf /logs/verifier/reward.json || true
    echo 0 > /logs/verifier/reward.txt || true
    chmod 0755 /logs/verifier || true
}
trap on_abort EXIT
trap 'exit 143' TERM INT HUP

# The submitted estimator runs as the unprivileged user "runner". Harbor creates the log
# directory world-writable and reads reward.json before reward.txt. Before any submitted code
# runs, make the directory root-only (owner root, mode 0700: the runner can neither list, read,
# write nor traverse it). It stays root-only for the whole of pytest, i.e. while any submitted code
# can run (tests/test_state.py, _lock_reward_dir, does the same before the first run).
chown root:root /logs/verifier 2>/dev/null || true    # owner and mode are asserted by _lock_reward_dir
chmod 0700 /logs/verifier

# Wall-time bound on the whole test session (6 runs of at most 600 s each plus two short probes),
# below [verifier].timeout_sec = 4200, so that the verdict is always written by this script. pytest
# runs in the background and the script waits for it, so a stop signal reaches the trap at once.
set +e
timeout --kill-after=20 3900 pytest -rA --ctrf /logs/verifier/ctrf.json /tests/test_state.py &
PYTEST_PID=$!
wait "$PYTEST_PID"
status=$?
PYTEST_PID=
set -e

# No submitted code is running any more. Discard anything planted at reward.json, overwrite the zero
# with the verdict, then reopen the directory for reading only (still owned by root and
# writable by root alone) so that Harbor can collect the reward.
kill_runner
rm -rf /logs/verifier/reward.json

case "$status" in
    0) echo 1 > /logs/verifier/reward.txt ;;    # every check passed
    1) echo 0 > /logs/verifier/reward.txt ;;    # the tests ran and at least one check failed
    *)
        # collection error, internal error, interrupted or timed-out run, usage error: a verifier
        # fault, never a pass. Keep the protected zero and fail loudly.
        echo 0 > /logs/verifier/reward.txt
        chmod 0755 /logs/verifier
        trap - EXIT
        echo "verifier error: pytest exited with status $status; reward 0 written" >&2
        exit "$status"
        ;;
esac
chmod 0755 /logs/verifier
trap - EXIT

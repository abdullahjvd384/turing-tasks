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
rm -rf /logs/verifier/reward.json /logs/verifier/reward.txt /logs/verifier/ctrf.json /logs/verifier/diagnostics.json

# Protected zero: from here on a reward of 0, written by root inside the root-only directory, is in
# place on every path until the single final write below replaces it. If anything ends this script
# early (an error under set -e, a signal, the verifier's own time limit), the reward read is 0.
echo 0 > /logs/verifier/reward.txt

kill_runner() {
    # pytest kills every runner process after each run; make sure none is left (the image has no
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
    # Any exit before the final write: stop pytest and the runner, keep (re-write) the protected zero,
    # reopen the directory for reading only.
    [ -n "$PYTEST_PID" ] && kill -TERM "$PYTEST_PID" 2>/dev/null
    kill_runner
    rm -rf /logs/verifier/reward.json /logs/verifier/reward.txt
    echo 0 > /logs/verifier/reward.txt
    chmod 0755 /logs/verifier
}
trap on_abort EXIT
trap 'exit 143' TERM INT HUP

# Backstop on the whole test session, so that the verdict is always written by this script (pytest runs in
# the background and the script waits for it, so a stop signal reaches the trap at once). It can never cut
# off a program that keeps the stated limits: the longest possible session of such a program is the
# network probe (at most 120 s) + the package probe (at most 300 s) + the limits probe (at most 300 s) + six
# runs of at most 1200 s each = 7920 s, plus cleanup between runs (a few seconds per run). The bound is 8400 s, and
# [verifier].timeout_sec = 9000 lies above it. The instruction states that no limit applies to the
# combined time of the runs beyond the 1200 s of each run.
set +e
timeout --kill-after=20 8400 pytest -rA --ctrf /logs/verifier/ctrf.json /tests/test_state.py &
PYTEST_PID=$!
wait "$PYTEST_PID"
status=$?
PYTEST_PID=
set -e

# No submitted code is running any more. Discard anything planted at the reward paths (files,
# directories or symlinks), then reopen the directory for reading only (still owned by root and
# writable by root alone) so that Harbor can collect the reward, and write the only reward.
kill_runner
rm -rf /logs/verifier/reward.json /logs/verifier/reward.txt
chmod 0755 /logs/verifier

case "$status" in
    0) echo 1 > /logs/verifier/reward.txt ;;    # every check passed
    1) echo 0 > /logs/verifier/reward.txt ;;    # the tests ran and at least one check failed
    *)
        # collection error, internal error, interrupted or timed-out run, usage error: a verifier
        # fault, never a pass. Keep the protected zero and fail loudly.
        echo 0 > /logs/verifier/reward.txt
        trap - EXIT
        echo "verifier error: pytest exited with status $status; reward 0 written" >&2
        exit "$status"
        ;;
esac
trap - EXIT

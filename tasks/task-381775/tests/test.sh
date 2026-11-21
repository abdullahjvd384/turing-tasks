#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier
# The test tooling lives in a directory only root can enter (tests/isolate_packages.py, tests/Dockerfile)
export PYTHONPATH=/opt/verifier-site

# Every reward is published by an atomic replacement: the value is written to a fresh file next to reward.txt and
# renamed onto it (rename(2) within one directory). From the first publish below, reward.txt therefore exists at
# every instant and holds either the protected 0 or the final verdict in full: it is never deleted, truncated or
# partly written, so no termination at any moment can leave the reward missing or empty. rename(2) replaces a planted
# symbolic link itself (never its target); only a planted directory must be removed first, before the first publish.
publish_reward() {
    rm -rf /logs/verifier/reward.txt.new
    if [ "$1" = 1 ]; then
        echo 1 > /logs/verifier/reward.txt.new
    else
        echo 0 > /logs/verifier/reward.txt.new
    fi
    mv -f -T /logs/verifier/reward.txt.new /logs/verifier/reward.txt
}

# Protected zero, before anything else can fail: from here on a reward of 0 is in place on every path until the single
# final publish below replaces it. If anything ends this script early (an error under set -e, a signal, the verifier's
# own time limit), the reward read is 0. Harbor reads reward.json before reward.txt: a planted one goes.
rm -rf /logs/verifier/reward.json
if [ -d /logs/verifier/reward.txt ] && [ ! -L /logs/verifier/reward.txt ]; then
    rm -rf /logs/verifier/reward.txt                  # a planted directory (rename cannot replace it); no reward exists yet
fi
publish_reward 0

# The submitted estimator runs as the unprivileged user "runner". Harbor creates the log
# directory world-writable and reads reward.json before reward.txt. Before any submitted code
# runs, make the directory root-only (owner root, mode 0700: the runner can neither list, read,
# write nor traverse it), with the zero already inside. It stays root-only for the whole of
# pytest, i.e. while any submitted code can run (tests/test_state.py, _lock_reward_dir, does the
# same before the first run).
chown root:root /logs/verifier 2>/dev/null || true    # owner and mode are asserted by _lock_reward_dir
chmod 0700 /logs/verifier
rm -rf /logs/verifier/ctrf.json /logs/verifier/diagnostics.json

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
    rm -rf /logs/verifier/reward.json
    publish_reward 0
    chmod 0755 /logs/verifier
}
trap on_abort EXIT
trap 'exit 143' TERM INT HUP

# Backstop on the whole test session, so that the verdict is always written by this script (pytest runs in
# the background and the script waits for it, so a stop signal reaches the trap at once). It can never cut
# off a program that keeps the stated limits: the longest possible session of such a program is the
# network probe (at most 120 s) + the package and limits probes (at most 300 s each) + six runs of at most
# 1200 s each = 7920 s, plus cleanup between runs (a few seconds per run). The bound is 8400 s, and
# [verifier].timeout_sec = 9000 lies above it. The instruction states that no limit applies to the
# combined time of the runs beyond the 1200 s of each run.
set +e
timeout --kill-after=20 8400 pytest -rA --ctrf /logs/verifier/ctrf.json /tests/test_state.py &
PYTEST_PID=$!
wait "$PYTEST_PID"
status=$?
PYTEST_PID=
set -e

# No submitted code is running any more (the runner could not enter the root-only directory while it ran). Discard a
# reward.json (Harbor would read it first), publish the verdict by atomic replacement of the protected zero, and only
# then reopen the directory for reading only (still owned by root and writable by root alone) so that Harbor can
# collect the reward.
kill_runner
rm -rf /logs/verifier/reward.json

case "$status" in
    0) publish_reward 1 ;;    # every check passed
    1) publish_reward 0 ;;    # the tests ran and at least one check failed
    *)
        # collection error, internal error, interrupted or timed-out run, usage error: a verifier
        # fault, never a pass. Keep the protected zero and fail loudly.
        publish_reward 0
        chmod 0755 /logs/verifier
        trap - EXIT
        echo "verifier error: pytest exited with status $status; reward 0 written" >&2
        exit "$status"
        ;;
esac
chmod 0755 /logs/verifier
trap - EXIT

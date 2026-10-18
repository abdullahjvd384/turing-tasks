"""Verifier for incubation-period-truncated-linelist.

The submitted estimator (/root/estimator/estimate.py) is executed on hidden outbreak line lists
that are drawn from the same family as the development line lists but with different epidemic
curves, incubation-period distributions and exposure-window patterns. Its estimates are compared
with the true quantiles of the incubation-period distribution each line list was simulated from
(known in closed form, not estimated):
  * median: absolute error at most TOL_MEDIAN days
  * 95th percentile: absolute error at most TOL_Q95 days
The task passes only if every hidden line list passes both checks.
A run counts only if the program exits with status 0 (see _run); nothing it leaves behind (files
anywhere, IPC objects, processes) survives into the next run (see _purge_runner_state).
Tolerance rule (README.md, Verification): each tolerance is the smallest multiple of 0.05 days that
is at least 1.2 x the reference's worst absolute error over 60 Monte Carlo replicates of the hidden
parameter sets (worst 0.162 -> 0.20 for the median, 0.355 -> 0.45 for the 95th percentile).
"""
import json
import math
import os
import pwd
import shutil
import signal
import stat
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

ESTIMATOR_DIR = Path("/root/estimator")
ENTRY = "estimate.py"
DATA_ROOT = Path(os.environ.get("INCUBATION_DATA_ROOT", "/tests/data"))
TRUTH = json.loads((DATA_ROOT / "ground_truth.json").read_text())
DATASETS = sorted(TRUTH)
CALL_TIMEOUT_SEC = 600
KEYS = ("median", "q95")

TOL_MEDIAN = 0.20
TOL_Q95 = 0.45


AS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0
RUNNER = "runner"


def _expose_estimator():
    """Let the unprivileged runner read and traverse /root/estimator in place.
    Symbolic links are never followed or re-permissioned, so a link to verifier-private files
    stays unreadable for the runner. The estimator is executed where it was collected; it is
    not copied anywhere."""
    if not AS_ROOT:
        return
    os.chmod("/root", 0o711)                               # traverse only, no listing
    try:
        os.chmod(ESTIMATOR_DIR, 0o755)
    except OSError:                                        # e.g. a read-only mount
        pass
    for root, dirs, files in os.walk(ESTIMATOR_DIR):       # os.walk does not follow links
        for name in dirs + files:
            p = os.path.join(root, name)
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                continue
            try:
                os.chmod(p, 0o755 if stat.S_ISDIR(st.st_mode) else 0o644)
            except OSError:                                # e.g. a read-only mount
                pass


def _kill_runner_processes():
    """Kill every process owned by the runner account, including detached children, so no
    submitted code survives its own invocation."""
    if not AS_ROOT:
        return
    uid = pwd.getpwnam(RUNNER).pw_uid
    for _ in range(5):
        found = False
        for pid in filter(str.isdigit, os.listdir("/proc")):
            try:
                with open(f"/proc/{pid}/status") as fh:
                    fields = dict(line.split(":", 1) for line in fh if ":" in line)
                if fields["State"].split()[0] == "Z":          # already dead, awaiting its reaper
                    continue
                if any(int(u) == uid for u in fields["Uid"].split()):
                    found = True
                    os.kill(int(pid), signal.SIGKILL)
            except (OSError, KeyError, IndexError, ValueError):
                pass
        if not found:
            return
        time.sleep(0.2)


# Never searched for runner files: kernel pseudo-filesystems, the deliverable (collected by
# Harbor, possibly with any owner; read-only for the runner), the verifier's own files and the
# reward directory (locked against the runner by _lock_reward_dir and test.sh).
PURGE_SKIP = {"/proc", "/sys", "/dev", str(ESTIMATOR_DIR), "/tests", "/logs"}
PURGE_EXTRA = ("/dev/shm", "/dev/mqueue")     # the writable places inside /dev
# Paths the runner account owned before any submitted code ran (none in this image: the account
# has a fixed unusual uid, no home directory and owns no file). Never deleted, so a host-mounted
# file that happens to carry the same uid is left alone.
PREEXISTING = set()


def _remove(path):
    """Delete a file, link or directory tree without following any link."""
    try:
        if stat.S_ISDIR(os.lstat(path).st_mode):
            shutil.rmtree(path, ignore_errors=True)
        else:
            os.unlink(path)
    except OSError:
        pass


def _runner_owned_paths(uid):
    """Every path owned by `uid`, outside PURGE_SKIP, without following links (a directory owned
    by `uid` is listed once, not its contents)."""
    found = []
    tops = [os.path.join("/", n) for n in os.listdir("/")] + [p for p in PURGE_EXTRA if os.path.isdir(p)]
    for top in tops:
        if top in PURGE_SKIP:
            continue
        try:
            st = os.lstat(top)
        except OSError:
            continue
        if st.st_uid == uid:
            found.append(top)
            continue
        if not stat.S_ISDIR(st.st_mode):
            continue
        for root, dirs, files in os.walk(top):                 # os.walk does not follow links
            for name in list(dirs) + files:
                p = os.path.join(root, name)
                try:
                    owned = p not in PURGE_SKIP and os.lstat(p).st_uid == uid
                except OSError:
                    continue
                if p in PURGE_SKIP or owned:
                    if name in dirs:
                        dirs.remove(name)
                if owned:
                    found.append(p)
    return found


def _record_preexisting():
    """Remember what the runner owns before any submitted code runs (see PREEXISTING)."""
    if AS_ROOT:
        PREEXISTING.update(_runner_owned_paths(pwd.getpwnam(RUNNER).pw_uid))


def _purge_runner_state():
    """Delete everything the runner account owns, so that nothing one run writes can be seen by a
    later run: every file, directory, link, socket or FIFO owned by the runner anywhere on the
    filesystem (its working directory, directly under /tmp, /var/tmp, /dev/shm or anywhere else
    it could write), and every System V shared-memory segment, message queue and semaphore set it
    owns. Runs before and after every run, on every exit path, after every runner process has
    been killed."""
    if not AS_ROOT:
        return
    uid = pwd.getpwnam(RUNNER).pw_uid
    for p in _runner_owned_paths(uid):
        if p not in PREEXISTING:
            _remove(p)
    # System V IPC objects outlive the processes that created them, and in a container root may
    # lack the capability to remove another user's objects: remove them as the runner itself
    # (`ipcrm --all` run by a normal user removes exactly the objects that user owns or created).
    owned_ipc = False
    for kind in ("shm", "msg", "sem"):
        try:
            with open(f"/proc/sysvipc/{kind}") as fh:
                header = fh.readline().split()
                rows = [dict(zip(header, line.split())) for line in fh]
        except OSError:
            continue
        owned_ipc |= any(str(uid) in (r.get("uid"), r.get("cuid")) for r in rows)
    if owned_ipc:
        subprocess.run(["ipcrm", "--all"], cwd="/", user=RUNNER, group=RUNNER, extra_groups=[],
                       env={"PATH": "/usr/bin:/bin"}, stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False, timeout=60)


def _stderr_tail(path, limit=4000):
    """The last `limit` bytes of the run's stderr log (read by the verifier, never by the runner)."""
    with open(path, "rb") as fh:
        fh.seek(max(0, os.fstat(fh.fileno()).st_size - limit))
        return fh.read().decode("utf-8", errors="replace")


def _stop(proc):
    """Kill the run's whole process group (the program is a session and group leader), then every
    other process of the runner account (children that left the group), then reap the program."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    _kill_runner_processes()
    proc.wait()


def _no_duplicate_keys(pairs):
    """object_pairs_hook for reading the program's output: a JSON object in which any key appears more
    than once is rejected. json.loads would otherwise keep only the last value, so
    {"median": 5, "median": 5, "q95": 10} would look like an object with exactly the required keys."""
    keys = [k for k, _ in pairs]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    if dup:
        raise ValueError(f"duplicate JSON key(s) {dup}: every key must appear exactly once")
    return dict(pairs)


def _run(dataset):
    """Run /root/estimator/estimate.py on one hidden line list as the unprivileged runner, in a
    fresh private working directory, with no state left by an earlier run.

    The run counts only if the program exits with status 0 within the time limit and leaves a
    regular output file; a crash, a signal, a timeout or a non-zero exit yields no usable output
    even if a valid file was written. The program gets no pipe to the verifier: stdin and stdout
    are /dev/null and stderr goes to a file in a root-only directory, opened by the verifier and
    inherited as a descriptor. On every exit path (normal, timeout, crash, missing or invalid
    output) the whole process group and every runner process are killed and every file and IPC
    object the runner owns is deleted (_purge_runner_state). Returns (parsed JSON or None, log)."""
    _kill_runner_processes()
    _purge_runner_state()                                  # nothing from an earlier run survives
    logdir = Path(tempfile.mkdtemp(prefix="runlog_"))      # 0700, root-owned: not reachable by path
    work = Path(tempfile.mkdtemp(prefix="incubation_"))    # 0700
    try:
        errlog = logdir / "stderr.log"
        data = work / "data"
        data.mkdir()
        # hidden files are stored as hidden_<name> and handed over under the documented names
        for name in ("cases.csv", "study.json"):
            shutil.copyfile(DATA_ROOT / dataset / f"hidden_{name}", data / name)
            os.chmod(data / name, 0o444)
        os.chmod(data, 0o555)
        out = work / "out.json"
        kwargs = {"start_new_session": True}
        if AS_ROOT:
            pw = pwd.getpwnam(RUNNER)
            os.chown(work, pw.pw_uid, pw.pw_gid)           # writable by the runner only
            kwargs.update(user=RUNNER, group=RUNNER, extra_groups=[])
        cmd = ["python3", str(ESTIMATOR_DIR / ENTRY), "--data-dir", str(data), "--output", str(out)]
        with open(errlog, "wb") as err:
            proc = subprocess.Popen(cmd, cwd=work, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=err, env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(work),
                                                     "NUMBA_CACHE_DIR": str(work / ".numba")}, **kwargs)
            try:
                proc.wait(timeout=CALL_TIMEOUT_SEC)
                timed_out = False
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                _stop(proc)
        if timed_out:
            return None, f"timed out after {CALL_TIMEOUT_SEC} s; process group killed"
        log = f"exit={proc.returncode}\nstderr (last 4000 bytes):\n{_stderr_tail(errlog)}"
        if proc.returncode != 0:
            return None, f"program exited with status {proc.returncode}; output ignored\n" + log
        if not out.is_file() or out.is_symlink():
            return None, "no output file written\n" + log
        try:
            return json.loads(out.read_text(), object_pairs_hook=_no_duplicate_keys), log
        except (ValueError, UnicodeDecodeError) as exc:          # JSONDecodeError is a ValueError
            return None, f"output is not valid JSON: {exc}\n" + log
    finally:
        _kill_runner_processes()
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(logdir, ignore_errors=True)
        _purge_runner_state()


def _lock_reward_dir():
    """The reward files are written only by tests/test.sh. Make the log directory root-owned
    and not writable by the runner, and drop anything planted there, before any submitted code
    runs (Harbor creates the directory world-writable and reads reward.json first)."""
    if not AS_ROOT:
        return
    logs = Path("/logs/verifier")
    logs.mkdir(parents=True, exist_ok=True)
    try:
        os.chown(logs, 0, 0)
        os.chmod(logs, 0o755)
    except OSError:
        pass
    for name in ("reward.json", "reward.txt"):
        p = logs / name
        if p.is_symlink() or p.is_file():
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p, ignore_errors=True)


@pytest.fixture(scope="module")
def results():
    _lock_reward_dir()
    _record_preexisting()                               # before any submitted code runs
    if ESTIMATOR_DIR.is_symlink() or not ESTIMATOR_DIR.is_dir():
        return {ds: (None, f"{ESTIMATOR_DIR} must be a real directory") for ds in DATASETS}
    _expose_estimator()
    try:
        return {ds: _run(ds) for ds in DATASETS}
    finally:
        _kill_runner_processes()
        _purge_runner_state()


def _is_number(x):
    """A JSON number: int or float, but not a bool (bool is a subclass of int) and not a string."""
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _contract(results, ds):
    """The complete output contract, checked in this order before any value is used: an output was
    produced; it is a JSON object with exactly the keys median and q95; both are JSON numbers (int
    or float, never strings or booleans, checked before any conversion); both are finite; the median
    is positive and q95 exceeds it. Returns (median, q95) only if every check holds. Every test that
    grades accuracy calls this first, so no correctness comparison ever runs on a non-conforming
    artifact."""
    res, log = results[ds]
    assert res is not None, f"{ds}: estimator produced no usable output: {log}"
    assert isinstance(res, dict), f"{ds}: top-level JSON must be an object"
    assert set(res) == set(KEYS), (f"{ds}: keys must be exactly {sorted(KEYS)}; "
                                   f"missing {sorted(set(KEYS) - set(res))}, extra {sorted(set(res) - set(KEYS))}")
    for key in KEYS:
        assert _is_number(res[key]), f"{ds}: '{key}' must be a JSON number, got {res[key]!r}"
    med, q95 = float(res["median"]), float(res["q95"])
    assert math.isfinite(med) and math.isfinite(q95), f"{ds}: values must be finite"
    assert med > 0, f"{ds}: median must be positive, got {med}"
    assert q95 > med, f"{ds}: q95 ({q95}) must be larger than the median ({med})"
    return med, q95


def test_estimator_present():
    """The deliverable /root/estimator/estimate.py exists."""
    assert (ESTIMATOR_DIR / ENTRY).is_file(), f"missing {ESTIMATOR_DIR / ENTRY}"


@pytest.mark.parametrize("ds", DATASETS)
def test_output_contract(results, ds):
    """Output JSON is an object with exactly the keys median and q95, each a JSON number (strings
    and booleans are rejected), finite and positive, with median < q95 (see _contract)."""
    _contract(results, ds)


@pytest.mark.parametrize("ds", DATASETS)
def test_median(results, ds):
    """The output first passes the complete contract (_contract); then the estimated median
    incubation period is within TOL_MEDIAN days of the true median of the incubation-period
    distribution the line list was simulated from."""
    med, _ = _contract(results, ds)
    true = TRUTH[ds]["median"]
    assert abs(med - true) <= TOL_MEDIAN, (
        f"{ds}: median {med:.3f} d, abs error {abs(med - true):.3f} > {TOL_MEDIAN}")


@pytest.mark.parametrize("ds", DATASETS)
def test_q95(results, ds):
    """The output first passes the complete contract (_contract); then the estimated 95th
    percentile of the incubation period is within TOL_Q95 days of the true 95th percentile of the
    incubation-period distribution the line list was simulated from."""
    _, q95 = _contract(results, ds)
    true = TRUTH[ds]["q95"]
    assert abs(q95 - true) <= TOL_Q95, (
        f"{ds}: q95 {q95:.3f} d, abs error {abs(q95 - true):.3f} > {TOL_Q95}")

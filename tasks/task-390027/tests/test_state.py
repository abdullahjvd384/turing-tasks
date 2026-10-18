"""Verifier for hawkes-shared-activity-branching.

The submitted estimator (/root/estimator/estimate.py) is executed on hidden datasets that are
drawn from the same generative family as the development datasets but with different
parameters. Its estimates are compared with the ground truth known by construction:
  * branching matrix: every entry within TOL_A (absolute)
  * spectral radius of the submitted matrix (recomputed here): within TOL_RHO (absolute)
  * endogenous fraction of every instrument: within TOL_F (absolute)
The task passes only if every hidden dataset passes every check.
Grading is offline: every launched program gets a seccomp filter that refuses IPv4/IPv6 sockets
(_disable_network), and a probe under the same filter must reach nothing (test_graded_offline).
A run counts only if the program exits with status 0 (see _run); nothing it leaves behind (files
anywhere, IPC objects, processes) survives into the next run (see _purge_runner_state).
Tolerance derivation: README.md, section Verification (Monte Carlo calibration).
"""
import ctypes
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

import numpy as np
import pytest

ESTIMATOR_DIR = Path("/root/estimator")
ENTRY = "estimate.py"
DATA_ROOT = Path(os.environ.get("HAWKES_DATA_ROOT", "/tests/data"))
TRUTH = json.loads((DATA_ROOT / "ground_truth.json").read_text())
DATASETS = sorted(TRUTH)
CALL_TIMEOUT_SEC = 600
D = 3

TOL_A = 0.10
TOL_RHO = 0.07
TOL_F = 0.10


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
    """Run /root/estimator/estimate.py on one hidden dataset as the unprivileged runner, in a
    fresh private working directory, with no state left by an earlier run.

    The run counts only if the program exits with status 0 within the time limit and leaves a
    regular output file; a crash, a signal, a timeout or a non-zero exit yields no usable output
    even if a valid file was written. The program gets no pipe to the verifier: stdin and stdout
    are /dev/null and stderr goes to a file in a root-only directory, opened by the verifier and
    inherited as a descriptor. It runs without network access (_disable_network). On every exit path (normal, timeout, crash, missing or invalid
    output) the whole process group and every runner process are killed and every file and IPC
    object the runner owns is deleted (_purge_runner_state). Returns (parsed JSON or None, log)."""
    _kill_runner_processes()
    _purge_runner_state()                                  # nothing from an earlier run survives
    logdir = Path(tempfile.mkdtemp(prefix="runlog_"))      # 0700, root-owned: not reachable by path
    work = Path(tempfile.mkdtemp(prefix="hawkes_"))        # 0700
    try:
        errlog = logdir / "stderr.log"
        data = work / "data"
        data.mkdir()
        # hidden files are stored as hidden_<name>.csv and handed over under the documented names
        for name in ("events.csv", "sessions.csv", "outages.csv"):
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
                                                     "NUMBA_CACHE_DIR": str(work / ".numba")},
                                    preexec_fn=_disable_network, **kwargs)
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


# ---------------------------------------------------------------- no network for submitted code
# The instruction says the program "must run without network access". The verifier does not rely
# on the container's network setting: every program it launches gets a seccomp filter, installed
# in the child before exec (no privilege needed: PR_SET_NO_NEW_PRIVS + SECCOMP_MODE_FILTER), under
# which socket() fails with EACCES for every address family except AF_UNIX and AF_NETLINK (local
# only: no IPv4, IPv6 or packet sockets, hence no TCP, UDP or DNS); io_uring, which could open
# sockets without the socket() call, and 32-bit (x32, i386, arm) system calls, which bypass the
# 64-bit numbering, fail the same way. Nothing else is restricted. All of this is stated in the
# instruction. The filter is inherited by every child and cannot be removed.
# test_graded_offline checks the result with a probe under the same filter.
_BPF = ((0x20, 0, 0, 4),                     # 0  A = seccomp_data.arch
        (0x15, 0, 5, 0xC000003E),            # 1  x86_64? else -> 7
        (0x20, 0, 0, 0),                     # 2  A = syscall number
        (0x45, 11, 0, 0x40000000),           # 3  x32 ABI syscall -> 15 (deny)
        (0x15, 7, 0, 41),                    # 4  socket -> 12
        (0x15, 9, 0, 425),                   # 5  io_uring_setup -> 15 (deny)
        (0x06, 0, 0, 0x7FFF0000),            # 6  allow
        (0x15, 0, 9, 0xC00000B7),            # 7  aarch64? else -> 17
        (0x20, 0, 0, 0),                     # 8  A = syscall number
        (0x15, 2, 0, 198),                   # 9  socket -> 12
        (0x15, 4, 0, 425),                   # 10 io_uring_setup -> 15 (deny)
        (0x06, 0, 0, 0x7FFF0000),            # 11 allow
        (0x20, 0, 0, 16),                    # 12 A = args[0] (address family)
        (0x15, 2, 0, 1),                     # 13 AF_UNIX -> 16 (allow)
        (0x15, 1, 0, 16),                    # 14 AF_NETLINK -> 16 (allow)
        (0x06, 0, 0, 0x00050000 | 13),       # 15 fail with EACCES
        (0x06, 0, 0, 0x7FFF0000),            # 16 allow
        (0x15, 1, 0, 0x40000003),            # 17 i386 (32-bit) system call -> 19 (deny)
        (0x15, 0, 1, 0x40000028),            # 18 arm (32-bit) system call -> 19 (deny), else -> 20
        (0x06, 0, 0, 0x00050000 | 13),       # 19 fail with EACCES
        (0x06, 0, 0, 0x7FFF0000))            # 20 allow (other architecture: not filtered)


class _SockFilter(ctypes.Structure):
    _fields_ = [("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte), ("jf", ctypes.c_ubyte), ("k", ctypes.c_uint)]


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(_SockFilter))]


_FILTER = (_SockFilter * len(_BPF))(*[_SockFilter(*ins) for ins in _BPF])
_PROG = _SockFprog(len(_BPF), _FILTER)
_LIBC = ctypes.CDLL(None, use_errno=True)
_LIBC.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]


def _disable_network():
    """preexec_fn of every launched program: install the no-network seccomp filter (see above)."""
    _LIBC.prctl(38, 1, 0, 0, 0)                                           # PR_SET_NO_NEW_PRIVS
    _LIBC.prctl(22, 2, ctypes.addressof(_PROG), 0, 0)                     # PR_SET_SECCOMP, FILTER


# Run as the runner under the same filter as the estimator. Exit status: 0 = IPv4/IPv6 sockets
# are refused (network disabled); 1 = sockets can be created but no public endpoint answers;
# 2 = a public endpoint (TCP to a public resolver, or a DNS lookup of pypi.org) was reached.
NET_PROBE = r'''
import socket, sys
targets = [(socket.AF_INET, ("1.1.1.1", 443)), (socket.AF_INET, ("8.8.8.8", 53)),
           (socket.AF_INET, ("9.9.9.9", 443)), (socket.AF_INET6, ("2606:4700:4700::1111", 443))]
refused, reached = 0, False
for family, addr in targets:
    try:
        s = socket.socket(family, socket.SOCK_STREAM)
    except PermissionError:
        refused += 1
        continue
    try:
        s.settimeout(3)
        s.connect(addr)
        reached = True
    except OSError:
        pass
    finally:
        s.close()
try:
    socket.setdefaulttimeout(3)
    reached = reached or bool(socket.getaddrinfo("pypi.org", 443))
except OSError:
    pass
sys.exit(2 if reached else (0 if refused == len(targets) else 1))
'''


@pytest.fixture(scope="module")
def offline():
    """Before any submitted code runs: lock the reward directory, record what the runner owns,
    then run NET_PROBE as the runner under the no-network filter, exactly as the estimator is
    launched. Returns the probe's exit status (see NET_PROBE)."""
    _lock_reward_dir()
    _record_preexisting()
    _kill_runner_processes()
    work = Path(tempfile.mkdtemp(prefix="netprobe_"))
    try:
        kwargs = {"start_new_session": True}
        if AS_ROOT:
            pw = pwd.getpwnam(RUNNER)
            os.chown(work, pw.pw_uid, pw.pw_gid)
            kwargs.update(user=RUNNER, group=RUNNER, extra_groups=[])
        proc = subprocess.Popen(["python3", "-c", NET_PROBE], cwd=work, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(work)},
                                preexec_fn=_disable_network, **kwargs)
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            pass
        finally:
            _stop(proc)
        return proc.returncode
    finally:
        _kill_runner_processes()
        shutil.rmtree(work, ignore_errors=True)
        _purge_runner_state()


@pytest.fixture(scope="module")
def results(offline):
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


def _typed_values(res, ds):
    """Check the JSON structure and value types before any numeric coercion, so that numeric
    strings, booleans or nested non-lists can never be accepted. Returns (A, f) as float arrays."""
    assert isinstance(res, dict), f"{ds}: top-level JSON must be an object"
    bm, ef = res.get("branching_matrix"), res.get("endogenous_fraction")
    assert isinstance(bm, list) and len(bm) == D and all(isinstance(r, list) and len(r) == D for r in bm), \
        f"{ds}: branching_matrix must be a list of {D} lists of {D} numbers"
    assert all(_is_number(x) for r in bm for x in r), f"{ds}: branching_matrix entries must be JSON numbers"
    assert isinstance(ef, list) and len(ef) == D, f"{ds}: endogenous_fraction must be a list of {D} numbers"
    assert all(_is_number(x) for x in ef), f"{ds}: endogenous_fraction entries must be JSON numbers"
    return np.asarray(bm, dtype=float), np.asarray(ef, dtype=float)


def _arrays(results, ds):
    res, log = results[ds]
    assert res is not None, f"{ds}: estimator produced no usable output: {log}"
    return _typed_values(res, ds)


def test_graded_offline(offline):
    """The program runs without network access, as the instruction requires. Every program the
    verifier launches gets the no-network seccomp filter (_disable_network); a probe launched
    exactly like the estimator (as the runner, under the filter) must reach no public endpoint:
    no TCP connection to 1.1.1.1, 8.8.8.8, 9.9.9.9 or 2606:4700:4700::1111 and no DNS lookup of
    pypi.org. Exit status 0 means IPv4/IPv6 sockets are refused outright, 1 that none answered."""
    assert offline in (0, 1), (f"a program launched by the verifier could reach the network "
                               f"(probe exit status {offline}); grading must be offline")


def test_estimator_present():
    """The deliverable /root/estimator/estimate.py exists."""
    assert (ESTIMATOR_DIR / ENTRY).is_file(), f"missing {ESTIMATOR_DIR / ENTRY}"


@pytest.mark.parametrize("ds", DATASETS)
def test_output_contract(results, ds):
    """Output JSON is an object with exactly the keys branching_matrix (a list of 3 lists of 3 JSON
    numbers) and endogenous_fraction (a list of 3 JSON numbers); strings and booleans are rejected;
    values finite, branching ratios non-negative, fractions in [0, 1]."""
    res, log = results[ds]
    assert res is not None, f"{ds}: estimator produced no usable output: {log}"
    assert isinstance(res, dict), f"{ds}: top-level JSON must be an object"
    expected = {"branching_matrix", "endogenous_fraction"}
    assert set(res) == expected, (f"{ds}: keys must be exactly {sorted(expected)}; "
                                  f"missing {sorted(expected - set(res))}, extra {sorted(set(res) - expected)}")
    A, f = _typed_values(res, ds)                       # JSON types checked before coercion
    assert np.all(np.isfinite(A)), f"{ds}: branching_matrix has non-finite entries"
    assert np.all(np.isfinite(f)), f"{ds}: endogenous_fraction has non-finite entries"
    assert np.all(A >= 0), f"{ds}: branching_matrix has negative entries"
    assert np.all((f >= 0) & (f <= 1)), f"{ds}: endogenous_fraction outside [0, 1]"


@pytest.mark.parametrize("ds", DATASETS)
def test_branching_matrix(results, ds):
    """Every entry of the branching matrix is within TOL_A of the true expected number of
    type-i events directly triggered by one type-j event."""
    A, _ = _arrays(results, ds)
    truth = np.asarray(TRUTH[ds]["branching_matrix"])
    err = np.abs(A - truth)
    i, j = np.unravel_index(np.argmax(err), err.shape)
    assert err.max() <= TOL_A, (f"{ds}: branching_matrix[{i}][{j}] = {A[i, j]:.4f}, "
                                f"abs error {err.max():.4f} > {TOL_A}")


@pytest.mark.parametrize("ds", DATASETS)
def test_spectral_radius(results, ds):
    """The spectral radius recomputed from the submitted branching matrix is within TOL_RHO
    of the true spectral radius."""
    A, _ = _arrays(results, ds)
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    true_rho = TRUTH[ds]["spectral_radius"]
    assert math.isfinite(rho) and abs(rho - true_rho) <= TOL_RHO, (
        f"{ds}: spectral radius {rho:.4f}, abs error {abs(rho - true_rho):.4f} > {TOL_RHO}")


@pytest.mark.parametrize("ds", DATASETS)
def test_endogenous_fraction(results, ds):
    """Every instrument's endogenous fraction is within TOL_F of the realised share of
    recorded events that were triggered by an earlier event."""
    _, f = _arrays(results, ds)
    truth = np.asarray(TRUTH[ds]["endogenous_fraction"])
    err = np.abs(f - truth)
    i = int(np.argmax(err))
    assert err.max() <= TOL_F, (f"{ds}: endogenous_fraction[{i}] = {f[i]:.4f}, "
                                f"abs error {err.max():.4f} > {TOL_F}")

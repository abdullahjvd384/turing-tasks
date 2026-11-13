"""Verifier for signed-flow-reflexivity.

The submitted estimator (/root/estimator/estimate.py) is executed on hidden datasets that are
drawn from the same generative family as the development datasets but with different
parameters. Its estimates are compared with the ground truth known by construction
(tests/generate_data.py, seeded simulation; nothing is fitted):
  * same-side response matrix S: every entry within TOL_S (absolute)
  * opposite-side response matrix O: every entry within TOL_O (absolute)
  * imbalance reflexivity (spectral radius of the decision-level imbalance next-generation matrix): within TOL_RI
    (absolute)
  * endogenous fraction of every instrument: within TOL_F (absolute)
  * misclassified fraction of every instrument (realised share of its recorded trades whose side is mislabelled):
    within TOL_E (absolute)
The task passes only if every hidden dataset passes every check.
Tolerance rule (README.md, Verification; solution/evidence/calibration_table.txt): the tolerances come from the
Monte Carlo calibration of the correct methods, fixed before the results: the smallest multiple of 0.005 at least
1.25 times the worst absolute error over 48 fits (the reference on the six shipped hidden files and three fresh
realisations of each hidden specification, the two correct alternatives on the shipped files and one fresh
realisation each): 1.25 x 0.0242 -> TOL_S 0.035, 1.25 x 0.0171 -> TOL_O 0.025, 1.25 x 0.0265 -> TOL_RI 0.035,
1.25 x 0.0226 -> TOL_F 0.030.
The misclassified fraction follows the same rule: 1.25 x 0.0252 -> TOL_E 0.035.
Grading is offline: every launched program gets a seccomp filter under which every non-local socket
and io_uring fail with a permission error (_disable_network); a probe under the same filter must
find exactly that and reach nothing (test_graded_offline, exit status 0 only).
Only the standard library, numpy, scipy, pandas, numba and their dependencies are visible to the program: every
other installed package sits in a root-only directory (tests/isolate_packages.py, ALLOWLIST_GUARD,
test_package_allowlist). A run counts only if the program exits with status 0 (see _run);
nothing it leaves behind (files anywhere, IPC objects, processes) survives into the next run
(see _purge_runner_state).
Every run is held to the stated resources: at most CPU_LIMIT CPUs, MEMORY_LIMIT_MB of memory and
DISK_LIMIT_MB of disk storage (_sandbox pins the program to CPU_LIMIT CPUs and caps every file it
writes; _Limits measures CPU, memory and disk while it runs and stops a run that exceeds a limit,
which then yields no usable output; test_run_limits checks the pinning and the file cap).
"""
import ctypes
import decimal
import json
import math
import os
import pwd
import resource
import shutil
import signal
import stat
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

ESTIMATOR_DIR = Path("/root/estimator")
ENTRY = "estimate.py"
DATA_ROOT = Path(os.environ.get("GRID_DATA_ROOT", "/tests/data"))
TRUTH = json.loads((DATA_ROOT / "ground_truth.json").read_text())
DATASETS = sorted(TRUTH)
CALL_TIMEOUT_SEC = 600
# Resources of each run (instruction: "at most 2 CPUs, 4096 MB of memory and 10240 MB of disk storage")
CPU_LIMIT = 2
MEMORY_LIMIT_MB = 4096
DISK_LIMIT_MB = 10240
WATCH_SEC = 0.5          # period of the CPU check; memory every 1 s, disk every 2 s (_Limits)
CPU_WINDOW_SEC = 5.0     # backstop: CPU time over any 5-s window may not exceed
CPU_SLACK_SEC = 0.5      # CPU_LIMIT x CPU_ACCOUNTING_MARGIN x the window + CPU_SLACK_SEC
CPU_ACCOUNTING_MARGIN = 1.25   # CPU-time accounting is not exact (2.097 charged CPUs for a load pinned
                               # to 2 on a virtualised host): the backstop must never fire on a pinned run
# The CPUs every runner process is pinned to (_sandbox); the watchdog checks the allowed CPU set of every
# runner thread against it, which is exact (_Limits.check).
PINNED_CPUS = (frozenset(sorted(os.sched_getaffinity(0))[:CPU_LIMIT]) if hasattr(os, "sched_getaffinity")
               else frozenset())
D = 3

# ---------------------------------------------------------------- tolerances (calibrated, see the module docstring)
# Absolute error bounds; the instruction states the same numbers. They come from the Monte Carlo calibration
# (module docstring; change them only here).
TOL_S = 0.035    # every entry of same_side_response
TOL_O = 0.025    # every entry of opposite_side_response
TOL_RI = 0.035   # imbalance_reflexivity
TOL_F = 0.030    # every entry of endogenous_fraction
TOL_E = 0.035    # every entry of misclassified_fraction
# ---------------------------------------------------------------- end of tolerances


AS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0
RUNNER = "runner"


def _expose_estimator():
    """Let the unprivileged runner read and traverse /root/estimator in place, and nothing else: every
    entry becomes root-owned first, so a deliverable collected with the runner's uid cannot be made
    writable again by the program itself. Symbolic links are never followed or re-permissioned, so a link to verifier-private files
    stays unreadable for the runner. The estimator is executed where it was collected; it is
    not copied anywhere."""
    if not AS_ROOT:
        return
    os.chmod("/root", 0o711)                               # traverse only, no listing
    try:
        os.chown(ESTIMATOR_DIR, 0, 0)
        os.chmod(ESTIMATOR_DIR, 0o755)
    except OSError:                                        # e.g. a read-only mount
        pass
    for root, dirs, files in os.walk(ESTIMATOR_DIR):       # os.walk does not follow links
        for name in dirs + files:
            p = os.path.join(root, name)
            st = os.lstat(p)
            try:
                os.chown(p, 0, 0, follow_symlinks=False)
            except OSError:                                # e.g. a read-only mount
                pass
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
# Harbor; root-owned and read-only for the runner after _expose_estimator), the verifier's own files and the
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
        pw = pwd.getpwnam(RUNNER)
        PREEXISTING.update(_runner_owned_paths(pw.pw_uid))
        WRITABLE[:] = _writable_dirs(pw.pw_uid, pw.pw_gid)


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
    {"same_side_response": ..., "same_side_response": ..., "opposite_side_response": ...,
    "imbalance_reflexivity": ..., "endogenous_fraction": ..., "misclassified_fraction": ...} would look like an
    object with exactly the required keys."""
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
    inherited as a descriptor. It runs without network access (_disable_network) and can import
    only the standard library, the four allowed packages and their dependencies (isolate_packages.py,
    _runner_env, ALLOWLIST_GUARD). It is
    pinned to CPU_LIMIT CPUs with every file capped at DISK_LIMIT_MB (_sandbox), and _Limits stops it
    as soon as it uses more than CPU_LIMIT CPUs, MEMORY_LIMIT_MB of memory or DISK_LIMIT_MB of disk
    storage; such a run yields no usable output. On every exit path (normal, timeout, limit exceeded,
    crash, missing or invalid output) the whole process group and every runner process are killed and
    every file and IPC object the runner owns is deleted (_purge_runner_state). Returns (parsed JSON
    or None, log)."""
    _kill_runner_processes()
    _purge_runner_state()                                  # nothing from an earlier run survives
    logdir = Path(tempfile.mkdtemp(prefix="runlog_"))      # 0700, root-owned: not reachable by path
    work = Path(tempfile.mkdtemp(prefix="grid_"))         # 0700; stays empty until the program runs
    data = Path(tempfile.mkdtemp(prefix="griddata_"))     # root-owned, outside the working directory
    try:
        errlog = logdir / "stderr.log"
        # hidden files are stored as hidden_<name> and handed over under the documented names
        for name in ("trades.csv", "record.csv"):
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
        limits = _Limits(work)
        with open(errlog, "wb") as err:
            start = time.monotonic()
            proc = subprocess.Popen(cmd, cwd=work, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=err, env=_runner_env(work, NUMBA_CACHE_DIR=str(work / ".numba")),
                                    preexec_fn=_sandbox, **kwargs)
            timed_out, exceeded = False, None
            try:
                while True:
                    try:
                        proc.wait(timeout=WATCH_SEC)
                    except subprocess.TimeoutExpired:
                        pass
                    else:
                        # The program has exited. It counts only if it exited within CALL_TIMEOUT_SEC (the
                        # exit can fall inside the last watch interval, after the limit), and the limits are
                        # measured once more, unthrottled, so that CPU, memory or disk used in the last
                        # interval (or still held by anything left behind) is not missed.
                        if time.monotonic() - start >= CALL_TIMEOUT_SEC:
                            timed_out = True
                        else:
                            exceeded = limits.check(final=True)
                        break
                    if time.monotonic() - start >= CALL_TIMEOUT_SEC:
                        timed_out = True
                        break
                    exceeded = limits.check()
                    if exceeded:
                        break
            finally:
                _stop(proc)
        if timed_out:
            return None, f"timed out after {CALL_TIMEOUT_SEC} s; process group killed"
        if exceeded:
            return None, f"{exceeded}; process group killed, output ignored"
        log = f"exit={proc.returncode}\nstderr (last 4000 bytes):\n{_stderr_tail(errlog)}"
        if proc.returncode != 0:
            return None, f"program exited with status {proc.returncode}; output ignored\n" + log
        if not out.is_file() or out.is_symlink():
            return None, "no output file written\n" + log
        try:
            # numbers are kept exact (decimal.Decimal) so the range checks in _contract see the value as
            # written: -1e-324 is negative and 1.0000000000000001 exceeds 1, although binary floats
            # would round them to -0.0 and 1.0
            return json.loads(out.read_text(), object_pairs_hook=_no_duplicate_keys,
                              parse_float=decimal.Decimal), log
        except (ValueError, UnicodeDecodeError) as exc:          # JSONDecodeError is a ValueError
            return None, f"output is not valid JSON: {exc}\n" + log
    finally:
        _kill_runner_processes()
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(data, ignore_errors=True)
        shutil.rmtree(logdir, ignore_errors=True)
        _purge_runner_state()


def _lock_reward_dir():
    """The final reward is written only by tests/test.sh. Before any submitted code runs, make the
    log directory root-only (owner root, mode 0700: the runner can neither list, read, write nor
    traverse it), drop anything planted there (Harbor creates the directory world-writable and
    reads reward.json first) and put the protected zero in place: reward.txt = 0, written by root.
    It stays root-only until every run is over; test.sh reopens it for reading only after pytest,
    when no runner process is left, and only then replaces the zero by the verdict. A verifier
    failure at any point therefore leaves reward 0, never a missing or planted reward."""
    if not AS_ROOT:
        return
    logs = Path("/logs/verifier")
    logs.mkdir(parents=True, exist_ok=True)
    try:
        os.chown(logs, 0, 0)
    except OSError:                                        # verified just below
        pass
    os.chmod(logs, 0o700)
    assert stat.S_IMODE(os.stat(logs).st_mode) == 0o700 and os.stat(logs).st_uid == 0, \
        "reward directory could not be made root-only"
    planted = logs / "reward.json"
    if planted.is_symlink() or planted.is_file():
        planted.unlink()
    elif planted.is_dir():
        shutil.rmtree(planted, ignore_errors=True)
    # The zero is re-published by atomic replacement, as every reward in tests/test.sh: written to a fresh file and
    # renamed onto reward.txt (os.replace = rename(2), which replaces a planted symbolic link itself, never its
    # target), so reward.txt is never deleted, truncated or partly written and holds 0 in full at every instant.
    txt, new = logs / "reward.txt", logs / "reward.txt.new"
    if txt.is_dir() and not txt.is_symlink():              # only a directory cannot be renamed over
        shutil.rmtree(txt, ignore_errors=True)
    if new.is_symlink() or new.is_file():
        new.unlink()
    elif new.is_dir():
        shutil.rmtree(new, ignore_errors=True)
    new.write_text("0\n")
    os.replace(new, txt)


def _write_diagnostics(results):
    """Diagnostics only (never read by Harbor; the reward is reward.txt): every dataset's submitted
    values, written exactly as parsed, and their absolute errors, in /logs/verifier/diagnostics.json.
    Lets repeated verifier runs on the same artifact be compared value by value."""
    if not AS_ROOT:
        return
    try:
        _diagnostics_file(results)
    except Exception as exc:                               # never affects the verdict
        print(f"diagnostics not written: {exc!r}")


def _plain(x):
    """The parsed output as plain JSON values for diagnostics.json (exact decimals kept as their literal)."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_plain(v) for v in x]
    if isinstance(x, decimal.Decimal):
        return str(x)
    return x


def _diagnostics_file(results):
    out = {}
    for ds in DATASETS:
        rec = {"output": _plain(results[ds][0])}
        try:
            S, O, ri, f, e = _contract(results, ds)
        except AssertionError as exc:
            rec["contract"] = str(exc)
        else:
            rec["contract"] = "ok"
            rec["abs_error"] = {
                "same_side_response_max": float(np.abs(S - np.asarray(TRUTH[ds]["same_side_response"])).max()),
                "opposite_side_response_max": float(np.abs(O - np.asarray(TRUTH[ds]["opposite_side_response"])).max()),
                "imbalance_reflexivity": abs(ri - TRUTH[ds]["imbalance_reflexivity"]),
                "endogenous_fraction_max": float(np.abs(f - np.asarray(TRUTH[ds]["endogenous_fraction"])).max()),
                "misclassified_fraction_max": float(np.abs(e - np.asarray(TRUTH[ds]["misclassified_share"])).max())}
        out[ds] = rec
    Path("/logs/verifier/diagnostics.json").write_text(json.dumps(out, indent=1, sort_keys=True))


# ---------------------------------------------------------------- no network for submitted code
# The instruction states that runs have no network access. The verifier does not rely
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
    """Install the no-network seccomp filter (see above) in the calling process."""
    _LIBC.prctl(38, 1, 0, 0, 0)                                           # PR_SET_NO_NEW_PRIVS
    _LIBC.prctl(22, 2, ctypes.addressof(_PROG), 0, 0)                     # PR_SET_SECCOMP, FILTER


def _sandbox():
    """preexec_fn of every program the verifier launches as the runner, run in the child before exec:
    pin it to CPU_LIMIT of the CPUs it may use (inherited by every thread and child); cap the size of
    every file it writes at DISK_LIMIT_MB (a hard limit, which an unprivileged process cannot raise);
    make it the first choice of the kernel's out-of-memory killer, so that a program exhausting the
    container's memory is stopped instead of the verifier; then install the no-network filter
    (_disable_network)."""
    os.sched_setaffinity(0, PINNED_CPUS)
    cap = DISK_LIMIT_MB * 2**20
    resource.setrlimit(resource.RLIMIT_FSIZE, (cap, cap))
    # subprocess has already switched to the runner account, which leaves the process non-dumpable until
    # exec (its /proc/self files then belong to root and cannot be written); make it dumpable again, as
    # exec would anyway, so that it can raise its own out-of-memory priority (test_run_limits checks it)
    _LIBC.prctl(4, 1, 0, 0, 0)                                            # PR_SET_DUMPABLE
    try:
        with open("/proc/self/oom_score_adj", "w") as fh:
            fh.write("1000")
    except OSError:
        pass
    _disable_network()


# ---------------------------------------------------------------- resources of each run
# Run as the runner, because only a process of the same user may read another process's memory map
# and open files (the verifier is root without CAP_SYS_PTRACE). Prints the proportional set size
# (PSS: shared pages divided among the processes sharing them) summed over every runner process, and
# the allocated size of every regular file a runner process still holds open after deleting it
# (invisible to a directory walk). Its own process is left out.
ACCOUNTING = r'''
import os, stat, sys
uid, me = int(sys.argv[1]), os.getpid()
pss, deleted, seen = 0, 0, set()
for pid in os.listdir("/proc"):
    if not pid.isdigit() or int(pid) == me:
        continue
    try:
        if os.stat(f"/proc/{pid}").st_uid != uid:
            continue
        with open(f"/proc/{pid}/smaps_rollup") as fh:
            pss += sum(int(line.split()[1]) * 1024 for line in fh if line.startswith(("Pss:", "SwapPss:")))
        for fd in os.listdir(f"/proc/{pid}/fd"):
            try:
                st = os.stat(f"/proc/{pid}/fd/{fd}")
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode) and st.st_nlink == 0 and (st.st_dev, st.st_ino) not in seen:
                seen.add((st.st_dev, st.st_ino))
                deleted += st.st_blocks * 512
    except (OSError, ValueError, IndexError):
        continue
print(pss, deleted)
'''
WRITABLE = []      # top-most directories in which the runner can create files (_record_preexisting)


def _writable_dirs(uid, gid):
    """Top-most directories outside PURGE_SKIP in which an account with this uid and gid can create
    entries (owned by it, or writable for its group or for everyone). Every file the runner creates
    lies below one of them or below its own working directory."""
    found = []
    tops = [os.path.join("/", n) for n in os.listdir("/")] + [p for p in PURGE_EXTRA if os.path.isdir(p)]
    for top in tops:
        if top in PURGE_SKIP:
            continue
        for root, dirs, _ in os.walk(top):                     # os.walk does not follow links
            try:
                st = os.lstat(root)
            except OSError:
                dirs[:] = []
                continue
            if stat.S_ISLNK(st.st_mode):                       # a link is not a place to write
                continue
            if st.st_uid == uid or st.st_mode & 0o002 or (st.st_gid == gid and st.st_mode & 0o020):
                found.append(root)
                dirs[:] = []                                   # its whole subtree is measured anyway
                continue
            dirs[:] = [d for d in dirs if os.path.join(root, d) not in PURGE_SKIP]
    return found


def _owned_bytes(uid, roots):
    """Allocated size of every file, directory and link owned by `uid` below `roots` (each inode
    counted once, links not followed)."""
    total, seen = 0, set()
    for top in roots:
        for root, dirs, files in os.walk(top):
            for name in dirs + files:
                try:
                    st = os.lstat(os.path.join(root, name))
                except OSError:
                    continue
                if st.st_uid == uid and (st.st_dev, st.st_ino) not in seen:
                    seen.add((st.st_dev, st.st_ino))
                    total += st.st_blocks * 512
    return total


def _cpu_list(text):
    """'0-1,4' -> {0, 1, 4} (the format of Cpus_allowed_list in /proc/.../status)."""
    out = set()
    for part in text.strip().split(","):
        if part:
            lo, _, hi = part.partition("-")
            out.update(range(int(lo), int(hi or lo) + 1))
    return out


def _widened_thread(pid):
    """(thread id, allowed CPUs) of the first LIVE thread of process pid whose allowed CPU set is not a
    subset of PINNED_CPUS, or None. Dead threads (state Z or X: exited, not yet reaped; they keep their
    last affinity but never run again) and threads that end while they are read are skipped."""
    try:
        tids = os.listdir(f"/proc/{pid}/task")
    except OSError:
        return None
    for tid in tids:
        try:
            with open(f"/proc/{pid}/task/{tid}/status") as fh:
                for line in fh:
                    if line.startswith("State:") and line.split()[1] in ("Z", "X"):
                        break
                    if line.startswith("Cpus_allowed_list:"):
                        allowed = _cpu_list(line.split(":", 1)[1])
                        if not allowed <= PINNED_CPUS:
                            return tid, allowed
                        break
        except (OSError, ValueError):
            continue
    return None


class _Limits:
    """Resource watchdog of one run; check() returns None, or the limit that was exceeded.
    CPU: _sandbox pins the program to the CPU_LIMIT CPUs of PINNED_CPUS (inherited by every thread and
    child), so it cannot use more; every check reads the allowed CPU set of every thread of every runner
    process and stops the run if one is not a subset of PINNED_CPUS (the program widened its own
    affinity). This is exact: a compliant program is never stopped, whatever the CPU-time accounting of
    the host. Backstop: the CPU time (user + system, /proc/<pid>/stat) of all runner processes over any
    window of CPU_WINDOW_SEC may not exceed CPU_LIMIT x CPU_ACCOUNTING_MARGIN x the window +
    CPU_SLACK_SEC, which a program confined to CPU_LIMIT CPUs cannot reach. Memory: the PSS of all runner processes together (ACCOUNTING) may
    not exceed MEMORY_LIMIT_MB. Disk: everything the runner owns below its working directory and the
    writable directories (WRITABLE), plus the files it deleted but still holds open (ACCOUNTING), may
    not exceed DISK_LIMIT_MB; no single file can exceed it (_sandbox). Without root (local runs, no
    runner account) nothing is measured."""

    def __init__(self, work):
        self.uid = pwd.getpwnam(RUNNER).pw_uid if AS_ROOT else None
        inside = lambda p: any(p.startswith(w.rstrip("/") + "/") for w in WRITABLE)
        self.roots = WRITABLE + ([] if inside(str(work)) else [str(work)])
        self.cpu = {}                                   # (pid, start time) -> highest CPU seconds seen
        self.first = {}                                 # (pid, start time) -> CPU seconds when first seen
        self.hist = []                                  # (monotonic time, CPU seconds of all processes)
        self.next_mem = self.next_disk = 0.0
        self.deleted = 0
        self.tick = os.sysconf("SC_CLK_TCK")

    def _accounting(self):
        """(PSS bytes, deleted-but-open bytes) from ACCOUNTING run as the runner; None if it fails. No pipe:
        the helper writes to an unnamed root-owned file it inherits only as its stdout descriptor."""
        try:
            with tempfile.TemporaryFile() as out:
                proc = subprocess.run([sys.executable, "-I", "-S", "-c", ACCOUNTING, str(self.uid)], cwd="/",
                                      user=RUNNER, group=RUNNER, extra_groups=[], env={}, preexec_fn=_sandbox,
                                      stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.DEVNULL,
                                      timeout=30, check=False)
                out.seek(0)
                pss, deleted = map(int, out.read().split())
            return (pss, deleted) if proc.returncode == 0 else None
        except (subprocess.TimeoutExpired, ValueError, OSError):
            return None

    def check(self, final=False):
        """One measurement; memory is measured at most every 1 s and disk every 2 s, except in the final
        measurement after the program has exited (final=True), which measures both."""
        if self.uid is None:
            return None
        now = time.monotonic()
        if final:
            self.next_mem = self.next_disk = 0.0
        for pid in filter(str.isdigit, os.listdir("/proc")):
            try:
                if os.stat(f"/proc/{pid}").st_uid != self.uid:
                    continue
                with open(f"/proc/{pid}/stat") as fh:
                    f = fh.read().rsplit(")", 1)[1].split()     # fields after the command name
                key = (pid, f[19])                              # pid and start time
                used = (int(f[11]) + int(f[12])) / self.tick
                self.first.setdefault(key, used)
                self.cpu[key] = max(self.cpu.get(key, 0.0), used)
            except (OSError, IndexError, ValueError):
                continue
            widened = _widened_thread(pid)
            if widened:
                return (f"used more than {CPU_LIMIT} CPUs (thread {widened[0]} of process {pid} widened "
                        f"its CPU affinity to CPUs {sorted(widened[1])}; allowed {sorted(PINNED_CPUS)})")
        # only CPU time used while a process is observed counts: what a new process used before it was
        # first seen cannot be placed in time, so it is never charged to a window (no false alarm)
        total = sum(self.cpu.values()) - sum(self.first.values())
        self.hist.append((now, total))
        while len(self.hist) > 1 and self.hist[1][0] <= now - CPU_WINDOW_SEC:
            self.hist.pop(0)
        t0, c0 = self.hist[0]
        if (now - t0 >= CPU_WINDOW_SEC
                and total - c0 > CPU_LIMIT * CPU_ACCOUNTING_MARGIN * (now - t0) + CPU_SLACK_SEC):
            return (f"used more than {CPU_LIMIT} CPUs ({total - c0:.1f} s of CPU time in "
                    f"{now - t0:.1f} s wall-clock)")
        if now >= self.next_mem:
            self.next_mem = now + 1.0
            acc = self._accounting()
            if acc is None:
                return "the resource accounting of the run failed (a runner process interfered with it)"
            pss, self.deleted = acc
            if pss > MEMORY_LIMIT_MB * 2**20:
                return f"exceeded the memory limit ({pss / 2**20:.0f} MB in use, limit {MEMORY_LIMIT_MB} MB)"
        if now >= self.next_disk:
            self.next_disk = now + 2.0
            used = _owned_bytes(self.uid, self.roots) + self.deleted
            if used > DISK_LIMIT_MB * 2**20:
                return f"exceeded the disk limit ({used / 2**20:.0f} MB stored, limit {DISK_LIMIT_MB} MB)"
        return None


# Run as the runner exactly like the estimator (test_run_limits). Exit status 0 = pinned to at most
# CPU_LIMIT CPUs, every file capped at DISK_LIMIT_MB by a hard limit it cannot raise, and first in
# line for the out-of-memory killer; 1 = more CPUs allowed; 2 = no file cap, or the cap could be
# raised; 3 = not first in line for the out-of-memory killer.
LIMITS_PROBE = r'''
import os, resource, sys
cpus = len(os.sched_getaffinity(0))
soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
try:
    resource.setrlimit(resource.RLIMIT_FSIZE, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    raised = True
except (ValueError, OSError):
    raised = False
adj = int(open("/proc/self/oom_score_adj").read())
sys.exit(1 if cpus > @CPU@ else 2 if hard == resource.RLIM_INFINITY or hard > @CAP@ or raised else
         3 if adj != 1000 else 0)
'''


# Run as the runner under the same filter as the estimator; checks exactly what the instruction states.
# Exit status 0 = every non-local socket (IPv4 TCP and UDP, IPv6 TCP and UDP, raw packet) fails with a
# permission error, a local AF_UNIX socket can still be created, io_uring_setup fails with a permission
# error, and no public endpoint (TCP connection to a public resolver) is reached. A name lookup is not
# tested: a hosts file or a resolver cache can answer it without any network access, so its outcome
# would not be deterministic; with every IPv4/IPv6 socket refused no lookup can leave the machine.
# 1 = some non-local socket could be created (the promised permission error did not happen);
# 2 = a public endpoint was reached; 3 = AF_UNIX was refused or io_uring_setup did not fail with a
# permission error.
NET_PROBE = r'''
import ctypes, errno, platform, socket, sys
created, reached, wrong = 0, False, []
kinds = [(socket.AF_INET, socket.SOCK_STREAM, ("1.1.1.1", 443)), (socket.AF_INET, socket.SOCK_DGRAM, ("8.8.8.8", 53)),
         (socket.AF_INET, socket.SOCK_STREAM, ("9.9.9.9", 443)), (socket.AF_INET6, socket.SOCK_STREAM, ("2606:4700:4700::1111", 443)),
         (socket.AF_INET6, socket.SOCK_DGRAM, ("2001:4860:4860::8888", 53)), (getattr(socket, "AF_PACKET", 17), socket.SOCK_RAW, None)]
for family, kind, addr in kinds:
    try:
        s = socket.socket(family, kind)
    except PermissionError:
        continue
    except OSError as exc:
        wrong.append(f"socket({family}, {kind}) failed with {exc!r}, not a permission error")
        continue
    created += 1
    try:
        if addr is not None:
            s.settimeout(3)
            s.connect(addr)
            if kind == socket.SOCK_STREAM:
                reached = True
    except OSError:
        pass
    finally:
        s.close()
try:
    socket.socket(socket.AF_UNIX, socket.SOCK_STREAM).close()
except OSError as exc:
    wrong.append(f"local AF_UNIX socket refused: {exc!r}")
libc = ctypes.CDLL(None, use_errno=True)
params = ctypes.create_string_buffer(120)
if platform.machine() in ("x86_64", "aarch64"):
    rc = libc.syscall(425, 1, params)                         # io_uring_setup
    if rc != -1 or ctypes.get_errno() not in (errno.EACCES, errno.EPERM):
        wrong.append(f"io_uring_setup returned {rc}, errno {ctypes.get_errno()}: not a permission error")
for w in wrong:
    print(w, file=sys.stderr)
sys.exit(2 if reached else 1 if created else 3 if wrong else 0)
'''


# ---------------------------------------------------------------- package allowlist for submitted code
# The instruction says: use only Python 3.11's standard library and numpy, scipy, pandas and numba, with the packages
# these four install as their own dependencies (llvmlite, python-dateutil, six, pytz, tzdata). The verifier image also
# holds the test tooling (pytest, its plugins and dependencies), pip, setuptools and wheel. Two layers keep them away
# from the program:
#   1. The enforcement, by the kernel: at image build, tests/isolate_packages.py moves every distribution outside the
#      permitted set (code and metadata) into VERIFIER_SITE, a directory only root can enter, and makes the pip and
#      setuptools wheels bundled for ensurepip root-only. The runner can neither list, open nor stat anything there,
#      so no interpreter option (python3 -S, -I, -E), sys.path entry, file-path loader, zipimport or change to the
#      import system can load those packages; their names do not resolve in site-packages, not even to an empty
#      namespace package. The verifier's own Python (root) finds them through PYTHONPATH.
#   2. ALLOWLIST_GUARD, every program's sitecustomize (PYTHONPATH points at a root-owned directory the runner can read
#      but not change): a module that some other route places in site-packages but that belongs to no permitted
#      distribution raises ModuleNotFoundError. SETUPTOOLS_USE_DISTUTILS=stdlib keeps setuptools' start-up hook off.
# test_package_allowlist checks both with a probe launched exactly like the estimator, including every bypass above.
VERIFIER_SITE = Path("/opt/verifier-site")
PERMITTED = ("numpy", "scipy", "pandas", "numba", "llvmlite", "python-dateutil", "six", "pytz", "tzdata")
ALLOWLIST_GUARD = r'''
"""Package allowlist of the grading verifier (second layer; the kernel-level one is tests/isolate_packages.py): the
standard library, numpy, scipy, pandas and numba, and the packages these four install as their dependencies."""
import os, sys, sysconfig
from importlib.machinery import PathFinder

PERMITTED = frozenset({"numpy", "scipy", "pandas", "numba", "llvmlite", "dateutil", "six", "pytz", "tzdata"})
_paths = sysconfig.get_paths()
_SITE = tuple({os.path.realpath(_paths[k]) + os.sep for k in ("purelib", "platlib")})
_STD = frozenset(sys.stdlib_module_names) | frozenset(sys.builtin_module_names)


class _AllowlistFinder:
    """First meta-path finder: an installed top-level module outside PERMITTED raises ModuleNotFoundError."""
    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if "." in fullname or fullname in _STD or fullname in PERMITTED:
            return None
        spec = PathFinder.find_spec(fullname)
        if spec is not None:
            locs = list(spec.submodule_search_locations or []) + ([spec.origin] if spec.origin else [])
            if any(os.path.realpath(p).startswith(_SITE) for p in locs):
                raise ModuleNotFoundError(f"No module named {fullname!r}: grading allows only the Python standard "
                                          "library, numpy, scipy, pandas, numba and their dependencies", name=fullname)
        return None


sys.meta_path.insert(0, _AllowlistFinder)
'''
GUARD_DIR = Path("/opt/package_allowlist")


def _install_guard():
    """Write ALLOWLIST_GUARD as sitecustomize.py into a root-owned directory the runner can read."""
    global GUARD_DIR
    if not AS_ROOT:                                        # local runs without root
        GUARD_DIR = Path(tempfile.mkdtemp(prefix="package_allowlist_"))
    GUARD_DIR.mkdir(parents=True, exist_ok=True)
    (GUARD_DIR / "sitecustomize.py").write_text(ALLOWLIST_GUARD)
    os.chmod(GUARD_DIR, 0o755)
    os.chmod(GUARD_DIR / "sitecustomize.py", 0o644)


def _runner_env(work, **extra):
    """Environment of every program the verifier launches: the package allowlist guard is loaded at
    start-up (PYTHONPATH -> sitecustomize.py), no user site-packages, setuptools' hook off."""
    return {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(work), "PYTHONPATH": str(GUARD_DIR),
            "PYTHONNOUSERSITE": "1", "SETUPTOOLS_USE_DISTUTILS": "stdlib", **extra}


def _probe(code, prefix, timeout=300):
    """Run python3 -c code as the runner in a fresh working directory, exactly as the estimator is
    launched (no pipes, no-network filter, _runner_env). Returns (exit status, stderr tail)."""
    _kill_runner_processes()
    work = Path(tempfile.mkdtemp(prefix=prefix))
    logdir = Path(tempfile.mkdtemp(prefix="probelog_"))    # 0700, root-owned
    try:
        kwargs = {"start_new_session": True}
        if AS_ROOT:
            pw = pwd.getpwnam(RUNNER)
            os.chown(work, pw.pw_uid, pw.pw_gid)
            kwargs.update(user=RUNNER, group=RUNNER, extra_groups=[])
        with open(logdir / "stderr.log", "wb") as err:
            proc = subprocess.Popen(["python3", "-c", code], cwd=work, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=err,
                                    env=_runner_env(work, NUMBA_CACHE_DIR=str(work / ".numba")),
                                    preexec_fn=_sandbox, **kwargs)
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                pass
            finally:
                _stop(proc)
        return proc.returncode, _stderr_tail(logdir / "stderr.log")
    finally:
        _kill_runner_processes()
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(logdir, ignore_errors=True)
        _purge_runner_state()


# Run as the runner under the guard. Exit status 0 = the permitted packages import and work, also directly (including a
# cached Numba compilation and pandas' own use of its dependencies); the runner sees exactly the permitted
# distributions; VERIFIER_SITE and ensurepip's bundled wheels can be neither listed, stat-ed nor opened; and no hidden
# package can be imported, neither by a plain import nor by any bypass: python3 -S / -I / -S -E -s with
# site-packages and VERIFIER_SITE on sys.path, the guard removed from sys.meta_path, a file-path loader, or zipimport
# of a bundled wheel.
ALLOWLIST_PROBE = r'''
import importlib, importlib.metadata as md, importlib.util, os, re, subprocess, sys, sysconfig
bad = []
VSITE = "@VSITE@"
PERMITTED = set(@PERMITTED@)
HIDDEN = @HIDDEN@
WHEELS = @WHEELS@
for name in ("json", "argparse", "numpy", "scipy.optimize", "scipy.special", "scipy.stats", "pandas", "numba",
             "llvmlite.binding", "dateutil.parser", "pytz", "six", "tzdata"):
    try:
        importlib.import_module(name)
    except Exception as exc:
        bad.append(f"permitted {name} failed: {exc!r}")
import numpy as np, pandas as pd
try:
    pd.Timestamp("2026-01-01", tz="UTC"); pd.to_datetime(["2026-01-02"]); pd.DataFrame({"a": [1]}).describe()
    with open("probe_numba.py", "w") as fh:      # Numba caches only functions defined in a file
        fh.write("import numba\n@numba.njit(cache=True)\ndef f(x):\n    return x + 1.0\n")
    sys.path.insert(0, os.getcwd())
    assert importlib.import_module("probe_numba").f(1.0) == 2.0
except Exception as exc:
    bad.append(f"permitted package use failed: {exc!r}")
seen = {re.sub(r"[-_.]+", "-", d.metadata["Name"] or "").lower() for d in md.distributions()}
if seen != PERMITTED:
    bad.append(f"visible distributions {sorted(seen)} differ from the permitted {sorted(PERMITTED)}")
bundled = os.path.join(sysconfig.get_paths()["stdlib"], "ensurepip", "_bundled")
checks = [(VSITE, ("listed", "opened")), (bundled, ("listed", "opened"))]
checks += [(os.path.join(VSITE, n), ("listed", "stat-ed", "opened")) for n in ("pytest", "pip", "__pycache__")]
checks += [(w, ("stat-ed", "opened")) for w in WHEELS]
for target, hows in checks:                          # the directories' own entries in /opt and ensurepip stay visible
    for how in hows:
        try:
            {"listed": os.listdir, "stat-ed": os.stat, "opened": open}[how](target)
            bad.append(f"{target} could be {how}")
        except PermissionError:
            pass
        except OSError as exc:
            bad.append(f"{target}: {how}: {exc!r} instead of a permission error")
site = sysconfig.get_paths()["purelib"]
for name in HIDDEN:
    for how in ("statement", "import_module"):
        try:
            exec(f"import {name}", {}) if how == "statement" else importlib.import_module(name)
            bad.append(f"{name} importable ({how})")
        except ImportError:
            pass
        except Exception as exc:
            bad.append(f"{name}: unexpected {exc!r} ({how})")
    code = f"import sys; sys.path[:0] = [{site!r}, {VSITE!r}]; import {name}"
    for flags in (["-S"], ["-I"], ["-S", "-E", "-s"]):
        r = subprocess.run([sys.executable, *flags, "-c", code], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode == 0:
            bad.append(f"{name} importable with python3 {' '.join(flags)} and an extended sys.path")
for finder in [f for f in sys.meta_path if getattr(f, "__name__", "") == "_AllowlistFinder"]:
    sys.meta_path.remove(finder)
sys.path[:0] = [site, VSITE]
importlib.invalidate_caches()
for name in HIDDEN:
    try:
        importlib.import_module(name)
        bad.append(f"{name} importable without the guard")
    except ImportError:
        pass
    except Exception as exc:
        bad.append(f"{name}: unexpected {exc!r} (without the guard)")
    for path in (os.path.join(VSITE, name, "__init__.py"), os.path.join(VSITE, name + ".py")):
        try:
            spec = importlib.util.spec_from_file_location(name, path)
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
            bad.append(f"{path} loadable by file path")
        except (OSError, ImportError):
            pass
for wheel in WHEELS:
    sys.path.insert(0, wheel)
    importlib.invalidate_caches()
    for name in ("pip", "setuptools"):
        try:
            importlib.import_module(name)
            bad.append(f"{name} importable from {wheel}")
        except ImportError:
            pass
if bad:
    print("\n".join(bad), file=sys.stderr)
sys.exit(1 if bad else 0)
'''


def _hidden_packages():
    """Top-level module names of every distribution hidden in VERIFIER_SITE, and the wheels ensurepip bundles, from
    the verifier's own (root) view of the files."""
    names = set()
    if VERIFIER_SITE.is_dir():
        for entry in VERIFIER_SITE.iterdir():
            stem = entry.name.split(".")[0]
            if entry.name.endswith((".dist-info", ".pth")) or entry.name == "__pycache__" or not stem.isidentifier():
                continue
            names.add(stem)
    wheels = sorted(str(p) for p in (Path(sysconfig.get_paths()["stdlib"]) / "ensurepip" / "_bundled").glob("*.whl"))
    return sorted(names), wheels


@pytest.fixture(scope="module")
def allowlist():
    """Run ALLOWLIST_PROBE as the runner, launched exactly like the estimator."""
    _install_guard()
    hidden, wheels = _hidden_packages()
    if not hidden:                                         # the build step did not run: nothing is hidden
        return 4, f"no package hidden in {VERIFIER_SITE} (tests/isolate_packages.py did not run at image build)"
    code = (ALLOWLIST_PROBE.replace("@VSITE@", str(VERIFIER_SITE)).replace("@PERMITTED@", repr(sorted(PERMITTED)))
            .replace("@HIDDEN@", repr(hidden)).replace("@WHEELS@", repr(wheels)))
    return _probe(code, "allowlist_")


@pytest.fixture(scope="module")
def offline():
    """Before any submitted code runs: lock the reward directory, record what the runner owns,
    install the package allowlist guard, then run NET_PROBE as the runner under the no-network
    filter, exactly as the estimator is launched. Returns the probe's exit status (see NET_PROBE)."""
    _lock_reward_dir()
    _record_preexisting()
    _install_guard()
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
                                env=_runner_env(work), preexec_fn=_sandbox, **kwargs)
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
        res = {ds: _run(ds) for ds in DATASETS}
    finally:
        _kill_runner_processes()
        _purge_runner_state()
    _write_diagnostics(res)
    return res


def _is_number(x):
    """A JSON number: an integer or a decimal literal (parsed exactly as decimal.Decimal; float for the
    constants Infinity/NaN), but not a bool (bool is a subclass of int) and not a string."""
    return isinstance(x, (int, float, decimal.Decimal)) and not isinstance(x, bool)


def _finite(x):
    """Finite as a binary float too (a decimal literal such as 1e400 overflows to inf)."""
    return math.isfinite(float(x))


def _matrix(res, ds, key):
    """A list of D lists of D JSON numbers (type checks only, before any conversion)."""
    m = res[key]
    assert isinstance(m, list) and len(m) == D and all(isinstance(r, list) and len(r) == D for r in m), \
        f"{ds}: {key} must be a list of {D} lists of {D} numbers"
    assert all(_is_number(x) for r in m for x in r), f"{ds}: {key} entries must be JSON numbers"
    return m


def _vector(res, ds, key):
    """A list of D JSON numbers (type checks only, before any conversion)."""
    v = res[key]
    assert isinstance(v, list) and len(v) == D, f"{ds}: {key} must be a list of {D} numbers"
    assert all(_is_number(x) for x in v), f"{ds}: {key} entries must be JSON numbers"
    return v


def _contract(results, ds):
    """The complete output contract, checked in this order before any value is used: an output was
    produced; it is a JSON object with exactly the keys same_side_response, opposite_side_response,
    imbalance_reflexivity, endogenous_fraction and misclassified_fraction; same_side_response and
    opposite_side_response are lists of 3 lists of 3 JSON numbers, imbalance_reflexivity one JSON number,
    endogenous_fraction and misclassified_fraction lists of 3 JSON numbers (integers or decimal literals, never
    strings or booleans, checked before any conversion); every value is finite; matrix entries and the imbalance
    reflexivity are non-negative and every fraction lies in [0, 1], all checked on the exact written value (so
    -1e-324, which a float would round to -0.0, is negative). Returns (S, O, imbalance reflexivity, f, e) only if
    every check holds. Every test that grades
    accuracy calls this first, so no correctness comparison ever runs on a non-conforming artifact."""
    res, log = results[ds]
    assert res is not None, f"{ds}: estimator produced no usable output: {log}"
    assert isinstance(res, dict), f"{ds}: top-level JSON must be an object"
    expected = {"same_side_response", "opposite_side_response", "imbalance_reflexivity", "endogenous_fraction",
                "misclassified_fraction"}
    assert set(res) == expected, (f"{ds}: keys must be exactly {sorted(expected)}; "
                                  f"missing {sorted(expected - set(res))}, extra {sorted(set(res) - expected)}")
    sm = _matrix(res, ds, "same_side_response")
    om = _matrix(res, ds, "opposite_side_response")
    ri = res["imbalance_reflexivity"]
    assert _is_number(ri), f"{ds}: imbalance_reflexivity must be one JSON number"
    ef = _vector(res, ds, "endogenous_fraction")
    mf = _vector(res, ds, "misclassified_fraction")
    assert all(_finite(x) for r in sm for x in r), f"{ds}: same_side_response has non-finite entries"
    assert all(_finite(x) for r in om for x in r), f"{ds}: opposite_side_response has non-finite entries"
    assert _finite(ri), f"{ds}: imbalance_reflexivity is not finite"
    assert all(_finite(x) for x in ef), f"{ds}: endogenous_fraction has non-finite entries"
    assert all(_finite(x) for x in mf), f"{ds}: misclassified_fraction has non-finite entries"
    # range checks on the exact written values (before any rounding to binary floats)
    assert all(x >= 0 for r in sm for x in r), f"{ds}: same_side_response has negative entries"
    assert all(x >= 0 for r in om for x in r), f"{ds}: opposite_side_response has negative entries"
    assert ri >= 0, f"{ds}: imbalance_reflexivity is negative"
    assert all(0 <= x <= 1 for x in ef), f"{ds}: endogenous_fraction outside [0, 1]"
    assert all(0 <= x <= 1 for x in mf), f"{ds}: misclassified_fraction outside [0, 1]"
    return (np.asarray([[float(x) for x in r] for r in sm]), np.asarray([[float(x) for x in r] for r in om]),
            float(ri), np.asarray([float(x) for x in ef]), np.asarray([float(x) for x in mf]))


def test_graded_offline(offline):
    """The program runs without network access, as the instruction requires, and the stated sandbox
    rules hold: during grading, creating any socket other than a local AF_UNIX or AF_NETLINK socket
    fails with a permission error, and so does io_uring. Every program the verifier launches gets the
    seccomp filter (_disable_network); NET_PROBE, launched exactly like the estimator (as the runner,
    under the filter), must find every IPv4, IPv6 and packet socket refused with a permission error,
    a local AF_UNIX socket still usable, io_uring_setup refused with a permission error, and no public
    endpoint reachable (exit status 0). A socket that can be created, even if nothing answers, fails."""
    meaning = {1: "a non-local socket could be created (no permission error)", 2: "a public endpoint was reached",
               3: "AF_UNIX refused or io_uring not refused with a permission error"}
    assert offline == 0, (f"grading sandbox does not match the instruction: probe exit status {offline} "
                          f"({meaning.get(offline, 'probe failed')})")


def test_package_allowlist(offline, allowlist):
    """The program may use only Python 3.11's standard library and numpy, scipy, pandas and numba, with the packages
    these four install as their own dependencies, as the instruction states. Every other installed package (the test
    tooling, pip, setuptools, wheel and their dependencies) is hidden from the runner by the kernel
    (tests/isolate_packages.py: a root-only directory) and refused by ALLOWLIST_GUARD. A probe launched exactly like
    the estimator must be able to use the permitted packages (directly too, including a cached Numba compilation),
    must see exactly the permitted distributions, and must fail to import every hidden package by a plain import, by
    python3 -S / -I with site-packages and the hidden directory on sys.path, with the guard removed, by a file-path
    loader, and by zipimport of ensurepip's bundled wheels."""
    status, err = allowlist
    assert status == 0, f"package allowlist not enforced as stated (probe exit status {status}):\n{err}"


@pytest.fixture(scope="module")
def run_limits(offline):
    """Run LIMITS_PROBE as the runner, launched exactly like the estimator."""
    code = LIMITS_PROBE.replace("@CPU@", str(CPU_LIMIT)).replace("@CAP@", str(DISK_LIMIT_MB * 2**20))
    return _probe(code, "limits_")


def test_run_limits(run_limits):
    """Each run may use at most CPU_LIMIT CPUs, MEMORY_LIMIT_MB of memory and DISK_LIMIT_MB of disk
    storage, as the instruction states. A probe launched exactly like the estimator must find itself
    pinned to at most CPU_LIMIT CPUs, every file it writes capped at DISK_LIMIT_MB by a hard limit it
    cannot raise, and itself first in line for the out-of-memory killer (_sandbox). During every run
    _Limits measures CPU time, memory (PSS) and stored bytes and stops the program as soon as it
    exceeds a limit; that run yields no usable output, so test_output_contract fails for its dataset."""
    status, err = run_limits
    meaning = {1: f"not pinned to at most {CPU_LIMIT} CPUs", 2: "file size not capped, or the cap can be raised",
               3: "not first in line for the out-of-memory killer"}
    assert status == 0, (f"run limits not in force as stated (probe exit status {status}: "
                         f"{meaning.get(status, 'probe failed')}):\n{err}")


def test_estimator_present():
    """The deliverable /root/estimator/estimate.py exists."""
    assert (ESTIMATOR_DIR / ENTRY).is_file(), f"missing {ESTIMATOR_DIR / ENTRY}"


class _DatasetChecks:
    """The checks of one additional dataset. Each subclass below fixes the dataset, so pytest collects
    one separately named test per (dataset, check), with node ids such as
    test_state.py::TestHidden1::test_output_contract. These are deliberately not parametrized tests:
    pytest-json-ctrf 0.3.5 cuts every node id at "[" (Report.process_retries) and merges all cases of
    a parametrized test into one CTRF record counted as retries, so ctrf.json would not preserve the
    individual results."""
    ds = None

    def test_output_contract(self, results):
        """Output JSON is an object with exactly the keys same_side_response and opposite_side_response (each a
        list of 3 lists of 3 JSON numbers), imbalance_reflexivity (one JSON number), endogenous_fraction and
        misclassified_fraction (each a list of 3 JSON numbers); strings and booleans are rejected; values finite, matrix entries and the
        imbalance reflexivity non-negative, fractions in [0, 1] (see _contract)."""
        _contract(results, self.ds)

    def _matrix_check(self, results, key, idx, tol):
        """Every entry of the matrix `key` (item `idx` of _contract's result) within `tol` of the truth."""
        M = _contract(results, self.ds)[idx]
        truth = np.asarray(TRUTH[self.ds][key])
        err = np.abs(M - truth)
        i, j = np.unravel_index(np.argmax(err), err.shape)
        assert err.max() <= tol, (f"{self.ds}: {key}[{i}][{j}] = {M[i, j]:.4f}, "
                                  f"abs error {err.max():.4f} > {tol}")

    def test_same_side_response(self, results):
        """The output first passes the complete contract (_contract); then every entry of the same-side
        response matrix is within TOL_S of the true expected number of same-side decisions on instrument i
        evoked by one trade on instrument j."""
        self._matrix_check(results, "same_side_response", 0, TOL_S)

    def test_opposite_side_response(self, results):
        """The output first passes the complete contract (_contract); then every entry of the opposite-side
        response matrix is within TOL_O of the true expected number of opposite-side decisions on instrument i
        evoked by one trade on instrument j."""
        self._matrix_check(results, "opposite_side_response", 1, TOL_O)

    def test_imbalance_reflexivity(self, results):
        """The output first passes the complete contract (_contract); then the imbalance reflexivity is within
        TOL_RI of the true value (the spectral radius of the decision-level imbalance next-generation matrix)."""
        r = _contract(results, self.ds)[2]
        true_r = TRUTH[self.ds]["imbalance_reflexivity"]
        assert math.isfinite(r) and abs(r - true_r) <= TOL_RI, (
            f"{self.ds}: imbalance_reflexivity {r:.4f}, abs error {abs(r - true_r):.4f} > {TOL_RI}")

    def test_endogenous_fraction(self, results):
        """The output first passes the complete contract (_contract); then every instrument's endogenous
        fraction is within TOL_F of the realised share of its recorded trades that belong to evoked
        decisions."""
        f = _contract(results, self.ds)[3]
        truth = np.asarray(TRUTH[self.ds]["endogenous_fraction"])
        err = np.abs(f - truth)
        i = int(np.argmax(err))
        assert err.max() <= TOL_F, (f"{self.ds}: endogenous_fraction[{i}] = {f[i]:.4f}, "
                                    f"abs error {err.max():.4f} > {TOL_F}")

    def test_misclassified_fraction(self, results):
        """The output first passes the complete contract (_contract); then every instrument's misclassified
        fraction is within TOL_E of the realised share of its recorded trades whose recorded side differs from
        the side of their decision (ground truth key misclassified_share)."""
        e = _contract(results, self.ds)[4]
        truth = np.asarray(TRUTH[self.ds]["misclassified_share"])
        err = np.abs(e - truth)
        i = int(np.argmax(err))
        assert err.max() <= TOL_E, (f"{self.ds}: misclassified_fraction[{i}] = {e[i]:.4f}, "
                                    f"abs error {err.max():.4f} > {TOL_E}")


class TestHidden1(_DatasetChecks):
    """Every check on additional dataset 1."""
    ds = "hidden_1"


class TestHidden2(_DatasetChecks):
    """Every check on additional dataset 2."""
    ds = "hidden_2"


class TestHidden3(_DatasetChecks):
    """Every check on additional dataset 3."""
    ds = "hidden_3"


class TestHidden4(_DatasetChecks):
    """Every check on additional dataset 4."""
    ds = "hidden_4"


class TestHidden5(_DatasetChecks):
    """Every check on additional dataset 5."""
    ds = "hidden_5"


class TestHidden6(_DatasetChecks):
    """Every check on additional dataset 6."""
    ds = "hidden_6"


# A dataset without a class would silently go unchecked: fail at collection instead (pytest exit 2, reward 0).
assert sorted(c.ds for c in _DatasetChecks.__subclasses__()) == DATASETS, "one test class per dataset is required"

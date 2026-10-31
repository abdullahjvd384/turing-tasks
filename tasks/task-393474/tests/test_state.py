"""Verifier for call-salience-dispersion.

The submitted estimator (/root/estimator/estimate.py) is executed on hidden datasets that are
drawn from the same generative family as the development datasets but with different
parameters. Its estimates are compared with the ground truth known by construction
(tests/generate_data.py, seeded simulation; nothing is fitted):
  * response matrix: every entry within TOL_A (absolute)
  * spectral radius of the submitted matrix (recomputed here): within TOL_RHO (absolute)
  * response fraction of every species: within TOL_F (absolute)
  * salience variance: relative error |V - V_true| / V_true within TOL_V
The task passes only if every hidden dataset passes every check.
Tolerance rule (README.md, Verification): each tolerance is the smallest multiple of 0.005 that is at
least 1.25 x the worst error of the correct methods (absolute for the matrix entries, the spectral radius and the
fractions, relative for the salience variance) over 48 fits: the reference on the six shipped hidden files and three
fresh realisations of each hidden specification, the structurally independent comparator and the approximation-free
variant on the shipped files and one fresh realisation each (solution/evidence/calibration_table.txt):
A 1.25 x 0.0196 = 0.0245 -> 0.025; spectral radius 1.25 x 0.0120 = 0.0150 -> 0.015; response fraction
1.25 x 0.0251 = 0.0314 -> 0.035; salience variance 1.25 x 0.1477 = 0.1846 -> 0.185 (relative).
Grading is offline: every launched program gets a seccomp filter under which every non-local socket
and io_uring fail with a permission error (_disable_network); a probe under the same filter must
find exactly that and reach nothing (test_graded_offline, exit status 0 only).
Only the standard library, numpy, scipy, pandas and numba can be imported (ALLOWLIST_GUARD,
test_package_allowlist). A run counts only if the program exits with status 0 (see _run);
nothing it leaves behind (files anywhere, IPC objects, processes) survives into the next run
(see _purge_runner_state).
"""
import ctypes
import decimal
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
DATA_ROOT = Path(os.environ.get("GRID_DATA_ROOT", "/tests/data"))
TRUTH = json.loads((DATA_ROOT / "ground_truth.json").read_text())
DATASETS = sorted(TRUTH)
CALL_TIMEOUT_SEC = 600
D = 3

TOL_A = 0.025
TOL_RHO = 0.015
TOL_F = 0.035
TOL_V = 0.185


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
    {"response_matrix": ..., "response_matrix": ..., "response_fraction": ...} would look like an object with exactly the required keys."""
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
    only the standard library and the four allowed packages (_runner_env, ALLOWLIST_GUARD). On every exit path (normal, timeout, crash, missing or invalid
    output) the whole process group and every runner process are killed and every file and IPC
    object the runner owns is deleted (_purge_runner_state). Returns (parsed JSON or None, log)."""
    _kill_runner_processes()
    _purge_runner_state()                                  # nothing from an earlier run survives
    logdir = Path(tempfile.mkdtemp(prefix="runlog_"))      # 0700, root-owned: not reachable by path
    work = Path(tempfile.mkdtemp(prefix="grid_"))         # 0700; stays empty until the program runs
    data = Path(tempfile.mkdtemp(prefix="griddata_"))     # root-owned, outside the working directory
    try:
        errlog = logdir / "stderr.log"
        # hidden files are stored as hidden_<name> and handed over under the documented names
        for name in ("calls.csv", "record.csv"):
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
                                    stderr=err, env=_runner_env(work, NUMBA_CACHE_DIR=str(work / ".numba")),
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
    for name in ("reward.json", "reward.txt"):
        p = logs / name
        if p.is_symlink() or p.is_file():
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
    (logs / "reward.txt").write_text("0\n")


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
            A, f, V = _contract(results, ds)
        except AssertionError as exc:
            rec["contract"] = str(exc)
        else:
            rho = float(np.max(np.abs(np.linalg.eigvals(A))))
            rec["contract"] = "ok"
            rec["abs_error"] = {
                "response_matrix_max": float(np.abs(A - np.asarray(TRUTH[ds]["response_matrix"])).max()),
                "spectral_radius": abs(rho - TRUTH[ds]["spectral_radius"]),
                "response_fraction_max": float(np.abs(f - np.asarray(TRUTH[ds]["response_fraction"])).max()),
                "salience_variance_rel": abs(V - TRUTH[ds]["salience_variance"]) / TRUTH[ds]["salience_variance"]}
        out[ds] = rec
    Path("/logs/verifier/diagnostics.json").write_text(json.dumps(out, indent=1, sort_keys=True))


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
# The instruction says: use only Python 3.11's standard library and numpy, scipy, pandas and numba.
# The verifier image also holds pytest and its plugins, pip, setuptools, wheel, packaging and Pygments,
# so the verifier enforces the list itself: every program it launches gets ALLOWLIST_GUARD as its
# sitecustomize (PYTHONPATH points at a root-owned directory the runner can read but not change), and
# SETUPTOOLS_USE_DISTUTILS=stdlib keeps setuptools' start-up hook from loading. Under the guard:
#   * a top-level module installed in site-packages that is not one of the four allowed packages or one
#     of their own dependencies (DEPENDENCIES) cannot be imported from anywhere: ModuleNotFoundError;
#   * the dependencies (llvmlite, dateutil, pytz, six, tzdata) load only when the allowed packages or
#     the standard library import them; importing one directly from submitted code fails the same way;
#   * the standard library, the four packages and the program's own modules import normally.
# test_package_allowlist checks all of this with a probe launched exactly like the estimator.
ALLOWLIST_GUARD = r'''
"""Package allowlist of the grading verifier: only the standard library, numpy, scipy, pandas, numba."""
import builtins, importlib, os, sys, sysconfig
from importlib.machinery import PathFinder

ALLOWED = frozenset({"numpy", "scipy", "pandas", "numba"})
DEPENDENCIES = frozenset({"llvmlite", "dateutil", "pytz", "six", "tzdata"})   # of the allowed packages
_paths = sysconfig.get_paths()
_SITE = tuple({os.path.realpath(_paths[k]) + os.sep for k in ("purelib", "platlib")})
_STDLIB = os.path.realpath(_paths["stdlib"]) + os.sep
_LIBS = tuple(s + n + os.sep for s in _SITE for n in ALLOWED | DEPENDENCIES) + tuple(
    s + n + ".py" for s in _SITE for n in DEPENDENCIES)
_SKIP = (os.path.dirname(os.path.realpath(importlib.__file__)) + os.sep, os.path.realpath(__file__))
_STD = frozenset(sys.stdlib_module_names) | frozenset(sys.builtin_module_names)


def _refuse(top):
    raise ModuleNotFoundError(f"No module named {top!r}: grading allows only the Python standard "
                              "library, numpy, scipy, pandas and numba", name=top)


def _installed(spec):
    """True if the module spec points into site-packages (an installed package)."""
    locs = list(spec.submodule_search_locations or []) + ([spec.origin] if spec.origin else [])
    return any(os.path.realpath(p).startswith(_SITE) for p in locs)


def _from_library(frame):
    """True if the import was requested by an allowed package, a dependency or the standard library
    (frames of the import machinery and of this guard are skipped)."""
    while frame is not None:
        fn = frame.f_code.co_filename
        if fn.startswith("<frozen") or os.path.realpath(fn).startswith(_SKIP):
            frame = frame.f_back
            continue
        fn = os.path.realpath(fn)
        return fn.startswith(_LIBS) or (fn.startswith(_STDLIB) and not fn.startswith(_SITE))
    return False


def _check(top, frame, spec):
    if top in _STD or top in ALLOWED or spec is None or not _installed(spec):
        return                                     # standard library, allowed, or the program's own
    if top not in DEPENDENCIES or not _from_library(frame):
        _refuse(top)


class _AllowlistFinder:
    """First meta-path finder: decides every top-level import that is not yet loaded."""
    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if "." not in fullname and fullname not in _STD and fullname not in ALLOWED:
            _check(fullname, sys._getframe(1), PathFinder.find_spec(fullname))
        return None


_import = builtins.__import__
_import_module = importlib.import_module


def _loaded_spec(top):
    mod = sys.modules.get(top)
    return getattr(mod, "__spec__", None) if mod is not None else None


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    """Already-loaded modules bypass the finders, so plain import statements are checked here too."""
    if level == 0 and name:
        top = name.partition(".")[0]
        if top not in _STD and top not in ALLOWED and top in sys.modules:
            _check(top, sys._getframe(1), _loaded_spec(top))
    return _import(name, globals, locals, fromlist, level)


def _guarded_import_module(name, package=None):
    if not name.startswith("."):
        top = name.partition(".")[0]
        if top not in _STD and top not in ALLOWED and top in sys.modules:
            _check(top, sys._getframe(1), _loaded_spec(top))
    return _import_module(name, package)


sys.meta_path.insert(0, _AllowlistFinder)
builtins.__import__ = _guarded_import
importlib.import_module = _guarded_import_module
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
                                    preexec_fn=_disable_network, **kwargs)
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


# Run as the runner under the guard. Exit status 0 = every allowed import works (including a cached
# Numba compilation and pandas' own use of its dependencies) and every other installed top-level module
# in site-packages, and every dependency imported directly, raises ModuleNotFoundError.
ALLOWLIST_PROBE = r'''
import importlib, os, sys, sysconfig
bad = []
for name in ("json", "argparse", "numpy", "scipy.optimize", "scipy.special", "scipy.stats", "pandas", "numba"):
    try:
        importlib.import_module(name)
    except Exception as exc:
        bad.append(f"allowed {name} failed: {exc!r}")
import numpy as np, pandas as pd
try:
    pd.Timestamp("2026-01-01", tz="UTC"); pd.to_datetime(["2026-01-02"]); pd.DataFrame({"a": [1]}).describe()
    with open("probe_numba.py", "w") as fh:      # Numba caches only functions defined in a file
        fh.write("import numba\n@numba.njit(cache=True)\ndef f(x):\n    return x + 1.0\n")
    sys.path.insert(0, os.getcwd())
    assert importlib.import_module("probe_numba").f(1.0) == 2.0
except Exception as exc:
    bad.append(f"allowed package use failed: {exc!r}")
site = sysconfig.get_paths()["purelib"]
tops = set()
for entry in os.listdir(site):
    if entry.endswith((".dist-info", ".egg-info", ".libs", ".pth")) or entry == "__pycache__":
        continue
    tops.add(entry.split(".")[0])
allowed = {"numpy", "scipy", "pandas", "numba"}
for name in sorted(tops - allowed):
    for how in ("statement", "import_module"):
        try:
            if how == "statement":
                exec(f"import {name}", {})
            else:
                importlib.import_module(name)
            bad.append(f"{name} importable ({how})")
        except ModuleNotFoundError:
            pass
        except Exception as exc:
            bad.append(f"{name}: unexpected {exc!r} ({how})")
if bad:
    print("\n".join(bad), file=sys.stderr)
sys.exit(1 if bad else 0)
'''


@pytest.fixture(scope="module")
def allowlist():
    """Run ALLOWLIST_PROBE as the runner, launched exactly like the estimator."""
    _install_guard()
    return _probe(ALLOWLIST_PROBE, "allowlist_")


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
                                env=_runner_env(work), preexec_fn=_disable_network, **kwargs)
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


def _contract(results, ds):
    """The complete output contract, checked in this order before any value is used: an output was
    produced; it is a JSON object with exactly the keys response_matrix, response_fraction and
    salience_variance; response_matrix is a list of 3 lists of 3 JSON numbers, response_fraction a list of 3
    JSON numbers and salience_variance one JSON number (integers or decimal literals, never strings or booleans, checked before any conversion);
    every value is finite; response ratios and the variance are non-negative and fractions lie in [0, 1], all checked
    on the exact written value (so -1e-324, which a float would round to -0.0, is negative). Returns (A, f, V) only if
    every check holds. Every test that grades accuracy calls this first, so no correctness comparison
    ever runs on a non-conforming artifact."""
    res, log = results[ds]
    assert res is not None, f"{ds}: estimator produced no usable output: {log}"
    assert isinstance(res, dict), f"{ds}: top-level JSON must be an object"
    expected = {"response_matrix", "response_fraction", "salience_variance"}
    assert set(res) == expected, (f"{ds}: keys must be exactly {sorted(expected)}; "
                                  f"missing {sorted(expected - set(res))}, extra {sorted(set(res) - expected)}")
    bm, ef, sv = res["response_matrix"], res["response_fraction"], res["salience_variance"]
    assert isinstance(bm, list) and len(bm) == D and all(isinstance(r, list) and len(r) == D for r in bm),         f"{ds}: response_matrix must be a list of {D} lists of {D} numbers"
    assert all(_is_number(x) for r in bm for x in r), f"{ds}: response_matrix entries must be JSON numbers"
    assert isinstance(ef, list) and len(ef) == D, f"{ds}: response_fraction must be a list of {D} numbers"
    assert all(_is_number(x) for x in ef), f"{ds}: response_fraction entries must be JSON numbers"
    assert _is_number(sv), f"{ds}: salience_variance must be a JSON number"
    assert all(_finite(x) for r in bm for x in r), f"{ds}: response_matrix has non-finite entries"
    assert all(_finite(x) for x in ef), f"{ds}: response_fraction has non-finite entries"
    assert _finite(sv), f"{ds}: salience_variance is not finite"
    # range checks on the exact written values (before any rounding to binary floats)
    assert all(x >= 0 for r in bm for x in r), f"{ds}: response_matrix has negative entries"
    assert all(0 <= x <= 1 for x in ef), f"{ds}: response_fraction outside [0, 1]"
    assert sv >= 0, f"{ds}: salience_variance is negative"
    return (np.asarray([[float(x) for x in r] for r in bm]), np.asarray([float(x) for x in ef]), float(sv))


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
    """The program may use only Python 3.11's standard library and numpy, scipy, pandas and numba,
    as the instruction states. Every program the verifier launches runs under ALLOWLIST_GUARD; a probe
    launched exactly like the estimator must be able to use the four packages (including a cached Numba
    compilation) and must get ModuleNotFoundError for every other package installed in the verifier
    image (pytest, pluggy, packaging, pip, setuptools, ...) and for the packages' own dependencies
    imported directly."""
    status, err = allowlist
    assert status == 0, f"package allowlist not enforced as stated (probe exit status {status}):\n{err}"


def test_estimator_present():
    """The deliverable /root/estimator/estimate.py exists."""
    assert (ESTIMATOR_DIR / ENTRY).is_file(), f"missing {ESTIMATOR_DIR / ENTRY}"


@pytest.mark.parametrize("ds", DATASETS)
def test_output_contract(results, ds):
    """Output JSON is an object with exactly the keys response_matrix (a list of 3 lists of 3 JSON
    numbers), response_fraction (a list of 3 JSON numbers) and salience_variance (one JSON number);
    strings and booleans are rejected; values finite, response ratios and the variance non-negative,
    fractions in [0, 1] (see _contract)."""
    _contract(results, ds)


@pytest.mark.parametrize("ds", DATASETS)
def test_response_matrix(results, ds):
    """The output first passes the complete contract (_contract); then every entry of the response matrix is within TOL_A of the true expected number of
    species-i calls directly evoked by one species-j call."""
    A, _, _ = _contract(results, ds)
    truth = np.asarray(TRUTH[ds]["response_matrix"])
    err = np.abs(A - truth)
    i, j = np.unravel_index(np.argmax(err), err.shape)
    assert err.max() <= TOL_A, (f"{ds}: response_matrix[{i}][{j}] = {A[i, j]:.4f}, "
                                f"abs error {err.max():.4f} > {TOL_A}")


@pytest.mark.parametrize("ds", DATASETS)
def test_spectral_radius(results, ds):
    """The output first passes the complete contract (_contract); then the spectral radius recomputed from the submitted response matrix is within TOL_RHO
    of the true spectral radius."""
    A, _, _ = _contract(results, ds)
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    true_rho = TRUTH[ds]["spectral_radius"]
    assert math.isfinite(rho) and abs(rho - true_rho) <= TOL_RHO, (
        f"{ds}: spectral radius {rho:.4f}, abs error {abs(rho - true_rho):.4f} > {TOL_RHO}")


@pytest.mark.parametrize("ds", DATASETS)
def test_response_fraction(results, ds):
    """The output first passes the complete contract (_contract); then every species' response fraction is within TOL_F of the realised share of
    its recorded calls that were evoked by an earlier call."""
    _, f, _ = _contract(results, ds)
    truth = np.asarray(TRUTH[ds]["response_fraction"])
    err = np.abs(f - truth)
    i = int(np.argmax(err))
    assert err.max() <= TOL_F, (f"{ds}: response_fraction[{i}] = {f[i]:.4f}, "
                                f"abs error {err.max():.4f} > {TOL_F}")


@pytest.mark.parametrize("ds", DATASETS)
def test_salience_variance(results, ds):
    """The output first passes the complete contract (_contract); then the salience variance is within
    TOL_V relative error of the variance of the generating salience law."""
    _, _, V = _contract(results, ds)
    true_v = TRUTH[ds]["salience_variance"]
    rel = abs(V - true_v) / true_v
    assert rel <= TOL_V, f"{ds}: salience_variance = {V:.4f}, relative error {rel:.4f} > {TOL_V}"

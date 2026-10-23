"""Verifier for amr-composite-effective-conductivity.

The submitted program (/root/solver/amr_poisson3d.py) is run once on each of four additional fields files (eight
conductivity fields each, unseen layouts and contrasts). For every field it must report k_eff, the total heat
flux through the face x = 0 of the stated two-level composite finite-volume discretisation with u = 1 on x = 0,
u = 0 on x = 1 and zero flux elsewhere. Ground truth (data/ground_truth.json) is computed offline by
tests/compute_truth.py, independently of the reference solver: the COO assembly of tests/composite_operator.py
(written from the instruction's entry list) solved by scipy CG preconditioned with pyamg smoothed aggregation to
rho2 <= 1e-12, with flux in and flux out agreeing to 1e-9. Per additional dataset:
  * the run must exit with status 0 within CALL_TIMEOUT_SEC and write the output JSON (_contract: exactly the key
    k_eff, a list of one positive finite JSON number per field, in file order);
  * every field: |k_eff / truth - 1| <= TOL_KEFF.
The task passes only if every additional dataset passes every check. TOL_KEFF = 1e-6 is a thousand times the
truth's own uncertainty (flux in versus flux out, 1e-9) and far below the k_eff error of every wrong-operator
control (README, Verification).
Grading is offline: every launched program gets a seccomp filter under which every non-local socket, io_uring
and 32-bit system calls fail with a permission error (_disable_network; test_graded_offline). Only the standard
library and numpy can be imported (ALLOWLIST_GUARD, test_package_allowlist), and once the interpreter has started
no executable memory can be mapped and no program can be executed (NATIVE_LOCK, test_native_code_refused). A run
counts only if the program exits with status 0 (see _run); nothing it leaves behind (files anywhere, IPC objects,
processes) survives into the next run (see _purge_runner_state).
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
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

TESTS = Path(__file__).resolve().parent
SOLVER_DIR = Path("/root/solver")
ENTRY = "amr_poisson3d.py"
PROBLEM_DIR = Path(os.environ.get("AMR_PROBLEM_DIR", "/root/problem"))
DATA_ROOT = Path(os.environ.get("AMR_DATA_ROOT", str(TESTS / "data")))
CALL_TIMEOUT_SEC = 120
TOL_KEFF = 1e-6
SOLVER_MAX_BYTES = 1_000_000
TRUTH = json.loads((DATA_ROOT / "ground_truth.json").read_text())
DATASETS = sorted(TRUTH)

AS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0
RUNNER = "runner"


def _no_duplicate_keys(pairs):
    """object_pairs_hook for every JSON file read here: an object in which a key appears twice is rejected
    (json.loads would otherwise keep only the last value)."""
    keys = [k for k, _ in pairs]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    if dup:
        raise ValueError(f"duplicate JSON key(s) {dup}")
    return dict(pairs)


def _n_fields(ds):
    return len(json.loads((DATA_ROOT / f"hidden_fields_{ds}.json").read_text(), object_pairs_hook=_no_duplicate_keys))


# ---------------------------------------------------------------- trusted problem modules
def _install_problem():
    """Install the trusted helper modules as /root/problem/geom3d.py and field3d.py (root-owned, read-only for
    everyone), exactly as in the agent image."""
    if not AS_ROOT and "AMR_PROBLEM_DIR" in os.environ:
        return
    if PROBLEM_DIR.exists():
        shutil.rmtree(PROBLEM_DIR)
    PROBLEM_DIR.mkdir(parents=True)
    for src, dst in (("problem_geom3d.py", "geom3d.py"), ("problem_field3d.py", "field3d.py")):
        shutil.copyfile(TESTS / src, PROBLEM_DIR / dst)
        os.chmod(PROBLEM_DIR / dst, 0o444)
    os.chmod(PROBLEM_DIR, 0o555)


# ---------------------------------------------------------------- isolation of submitted code
def _expose_solver():
    """Let the unprivileged runner read and traverse /root/solver in place (never following links)."""
    if not AS_ROOT:
        return
    os.chmod("/root", 0o711)                               # traverse only, no listing
    try:
        os.chmod(SOLVER_DIR, 0o755)
    except OSError:
        pass
    for root, dirs, files in os.walk(SOLVER_DIR):
        for name in dirs + files:
            p = os.path.join(root, name)
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                continue
            try:
                os.chmod(p, 0o755 if stat.S_ISDIR(st.st_mode) else 0o644)
            except OSError:
                pass


def _kill_runner_processes():
    """Kill every process owned by the runner account, including detached children."""
    if not AS_ROOT:
        return
    uid = pwd.getpwnam(RUNNER).pw_uid
    for _ in range(5):
        found = False
        for pid in filter(str.isdigit, os.listdir("/proc")):
            try:
                with open(f"/proc/{pid}/status") as fh:
                    fields = dict(line.split(":", 1) for line in fh if ":" in line)
                if fields["State"].split()[0] == "Z":
                    continue
                if any(int(u) == uid for u in fields["Uid"].split()):
                    found = True
                    os.kill(int(pid), signal.SIGKILL)
            except (OSError, KeyError, IndexError, ValueError):
                pass
        if not found:
            return
        time.sleep(0.2)


PURGE_SKIP = {"/proc", "/sys", "/dev", str(SOLVER_DIR), "/tests", "/logs"}
PURGE_EXTRA = ("/dev/shm", "/dev/mqueue")
PREEXISTING = set()


def _remove(path):
    try:
        if stat.S_ISDIR(os.lstat(path).st_mode):
            shutil.rmtree(path, ignore_errors=True)
        else:
            os.unlink(path)
    except OSError:
        pass


def _runner_owned_paths(uid):
    """Every path owned by `uid`, outside PURGE_SKIP, without following links."""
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
        for root, dirs, files in os.walk(top):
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
    if AS_ROOT:
        PREEXISTING.update(_runner_owned_paths(pwd.getpwnam(RUNNER).pw_uid))


def _purge_runner_state():
    """Delete everything the runner account owns (files, directories, links, sockets, FIFOs anywhere, and
    its System V IPC objects). Runs before and after every run, on every exit path, after every runner
    process has been killed."""
    if not AS_ROOT:
        return
    uid = pwd.getpwnam(RUNNER).pw_uid
    for p in _runner_owned_paths(uid):
        if p not in PREEXISTING:
            _remove(p)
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
    with open(path, "rb") as fh:
        fh.seek(max(0, os.fstat(fh.fileno()).st_size - limit))
        return fh.read().decode("utf-8", errors="replace")


def _stop(proc):
    """Kill the run's whole process group, then every other runner process, then reap the program."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    _kill_runner_processes()
    proc.wait()


def _run(ds):
    """Run /root/solver/amr_poisson3d.py on additional dataset `ds` as the unprivileged runner, in a fresh empty
    private working directory, with no state left by an earlier run.

    The fields file is handed over in its own root-owned read-only directory outside the working directory.
    The run counts only if the program exits with status 0 within CALL_TIMEOUT_SEC and leaves a regular output
    file in the working directory; otherwise it yields no output even if a file was written. No pipe to the verifier: stdin and stdout are /dev/null, stderr goes to a file in a root-only
    directory. Network, native code and unlisted packages are refused (_disable_network, ALLOWLIST_GUARD).
    On every exit path the process group and every runner process are killed and every file and IPC object
    the runner owns is deleted (_purge_runner_state). Returns (parsed JSON or None, wall-clock seconds, log)."""
    _kill_runner_processes()
    _purge_runner_state()
    logdir = Path(tempfile.mkdtemp(prefix="runlog_"))
    work = Path(tempfile.mkdtemp(prefix="amr_"))
    data = Path(tempfile.mkdtemp(prefix="amrdata_"))
    try:
        errlog = logdir / "stderr.log"
        shutil.copyfile(DATA_ROOT / f"hidden_fields_{ds}.json", data / "fields.json")
        os.chmod(data / "fields.json", 0o444)
        os.chmod(data, 0o555)
        out = work / "k_eff.json"
        kwargs = {"start_new_session": True}
        if AS_ROOT:
            pw = pwd.getpwnam(RUNNER)
            os.chown(work, pw.pw_uid, pw.pw_gid)
            kwargs.update(user=RUNNER, group=RUNNER, extra_groups=[])
        cmd = ["python3", str(SOLVER_DIR / ENTRY), "--fields", str(data / "fields.json"), "--output", str(out)]
        with open(errlog, "wb") as err:
            t0 = time.perf_counter()
            proc = subprocess.Popen(cmd, cwd=work, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=err, env=_runner_env(work), preexec_fn=_disable_network, **kwargs)
            try:
                proc.wait(timeout=CALL_TIMEOUT_SEC)
                timed_out = False
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                wall = time.perf_counter() - t0
                _stop(proc)
        if timed_out:
            return None, wall, f"timed out after {CALL_TIMEOUT_SEC} s; process group killed"
        log = f"exit={proc.returncode}\nstderr (last 4000 bytes):\n{_stderr_tail(errlog)}"
        if proc.returncode != 0:
            return None, wall, f"program exited with status {proc.returncode}; output ignored\n" + log
        if not out.is_file() or out.is_symlink():
            return None, wall, "no output file written\n" + log
        try:
            # numbers are kept exact (decimal.Decimal) so the range checks in _contract see the value as written
            return json.loads(out.read_text(), object_pairs_hook=_no_duplicate_keys,
                              parse_float=decimal.Decimal), wall, log
        except (ValueError, UnicodeDecodeError) as exc:
            return None, wall, f"output is not valid JSON: {exc}\n" + log
    finally:
        _kill_runner_processes()
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(data, ignore_errors=True)
        shutil.rmtree(logdir, ignore_errors=True)
        _purge_runner_state()


def _lock_reward_dir():
    """Make /logs/verifier root-only (0700) before any submitted code runs and drop anything planted there;
    test.sh reopens it for reading only after pytest, when no runner process is left."""
    if not AS_ROOT:
        return
    logs = Path("/logs/verifier")
    logs.mkdir(parents=True, exist_ok=True)
    try:
        os.chown(logs, 0, 0)
    except OSError:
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


# ---------------------------------------------------------------- no network for submitted code
# Every program the verifier launches gets this seccomp filter, installed in the child before exec
# (PR_SET_NO_NEW_PRIVS + SECCOMP_MODE_FILTER): socket() fails with EACCES for every address family except
# AF_UNIX and AF_NETLINK; io_uring_setup and every 32-bit (x32, i386, arm) system call fail the same way.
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


# ---------------------------------------------------------------- package allowlist and native-code lock
# The instruction says: use only Python 3.11's standard library and numpy, with no native code of the
# program's own and no other programs. Every launched program gets ALLOWLIST_GUARD as its sitecustomize
# (PYTHONPATH points at a root-owned directory the runner can read but not change):
#   * an installed top-level module that is not numpy (pytest, pluggy, pip, setuptools, ...) cannot be
#     imported: ModuleNotFoundError;
#   * NATIVE_LOCK: every shared library of the standard library (lib-dynload) and of numpy is mapped first
#     (dlopen, no module code runs), then a second seccomp filter is installed under which mmap(),
#     mprotect() and pkey_mprotect() fail with EACCES whenever PROT_EXEC is requested, and execve() and
#     execveat() fail with EACCES. From then on no new native code can be loaded (ctypes.CDLL of any other
#     library fails) and no program can be started; importing the standard library and numpy still works
#     because their libraries are already mapped.
# test_package_allowlist and test_native_code_refused check this with probes launched exactly like the solver.
ALLOWLIST_GUARD = r'''
"""Package allowlist and native-code lock of the grading verifier: only the standard library and numpy."""
import builtins, importlib, os, sys, sysconfig
from importlib.machinery import PathFinder

ALLOWED = frozenset({"numpy"})
_paths = sysconfig.get_paths()
_SITE = tuple({os.path.realpath(_paths[k]) + os.sep for k in ("purelib", "platlib")})
_STD = frozenset(sys.stdlib_module_names) | frozenset(sys.builtin_module_names)


def _refuse(top):
    raise ModuleNotFoundError(f"No module named {top!r}: only the Python standard library and numpy "
                              "can be imported", name=top)


def _installed(spec):
    locs = list(spec.submodule_search_locations or []) + ([spec.origin] if spec.origin else [])
    return any(os.path.realpath(p).startswith(_SITE) for p in locs)


def _check(top, spec):
    if top in _STD or top in ALLOWED or spec is None or not _installed(spec):
        return
    _refuse(top)


class _AllowlistFinder:
    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if "." not in fullname and fullname not in _STD and fullname not in ALLOWED:
            _check(fullname, PathFinder.find_spec(fullname))
        return None


_import = builtins.__import__
_import_module = importlib.import_module


def _loaded_spec(top):
    mod = sys.modules.get(top)
    return getattr(mod, "__spec__", None) if mod is not None else None


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and name:
        top = name.partition(".")[0]
        if top not in _STD and top not in ALLOWED and top in sys.modules:
            _check(top, _loaded_spec(top))
    return _import(name, globals, locals, fromlist, level)


def _guarded_import_module(name, package=None):
    if not name.startswith("."):
        top = name.partition(".")[0]
        if top not in _STD and top not in ALLOWED and top in sys.modules:
            _check(top, _loaded_spec(top))
    return _import_module(name, package)


sys.meta_path.insert(0, _AllowlistFinder)
builtins.__import__ = _guarded_import
importlib.import_module = _guarded_import_module


def _native_lock():
    """NATIVE_LOCK: map every library of the standard library and numpy, then forbid executable mappings
    and execve. Exits with status 70 if the filter cannot be installed (nothing may run unlocked)."""
    import ctypes
    import struct
    libs = []
    dyn = os.path.join(_paths["stdlib"], "lib-dynload")
    for root in [dyn] + [os.path.join(s, d) for s in _SITE for d in ("numpy", "numpy.libs")]:
        for dirpath, _dirs, files in os.walk(root):
            libs += [os.path.join(dirpath, f) for f in files if ".so" in f]
    for lib in sorted(libs):
        try:
            ctypes.CDLL(lib, mode=getattr(os, "RTLD_LAZY", 1) | getattr(os, "RTLD_LOCAL", 0))
        except OSError:
            pass
    ALLOW, DENY = 0x7FFF0000, 0x00050000 | 13
    LD, JEQ, JSET, RET = 0x20, 0x15, 0x45, 0x06
    prog = [("x86", LD, 4, None, None), (None, JEQ, 0xC000003E, "x86nr", "armchk")]
    def arch(tag, execve, execveat, mm, mp, pk):
        return [(tag, LD, 0, None, None), (None, JEQ, execve, "deny", None), (None, JEQ, execveat, "deny", None),
                (None, JEQ, mm, "prot", None), (None, JEQ, mp, "prot", None), (None, JEQ, pk, "prot", None),
                (None, RET, ALLOW, None, None)]
    prog = prog[:1] + prog[1:]
    prog += arch("x86nr", 59, 322, 9, 10, 329)
    prog += [("armchk", JEQ, 0xC00000B7, "armnr", "allow")]
    prog += arch("armnr", 221, 281, 222, 226, 288)
    prog += [("prot", LD, 32, None, None), (None, JSET, 4, "deny", "allow"),
             ("deny", RET, DENY, None, None), ("allow", RET, ALLOW, None, None)]
    where = {tag: i for i, (tag, *_rest) in enumerate(prog) if tag}
    raw = b""
    for i, (_tag, code, k, jt, jf) in enumerate(prog):
        t = where[jt] - i - 1 if jt else 0
        f = where[jf] - i - 1 if jf else 0
        raw += struct.pack("HBBI", code, t, f, k)
    buf = ctypes.create_string_buffer(raw, len(raw))
    class Fprog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]
    fp = Fprog(len(prog), ctypes.addressof(buf))
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    if libc.prctl(38, 1, 0, 0, 0) != 0 or libc.prctl(22, 2, ctypes.addressof(fp), 0, 0) != 0:
        os.write(2, b"native-code lock could not be installed\n")
        os._exit(70)


_native_lock()
del _native_lock
'''
GUARD_DIR = Path("/opt/package_allowlist")


def _install_guard():
    global GUARD_DIR
    if not AS_ROOT:
        GUARD_DIR = Path(tempfile.mkdtemp(prefix="package_allowlist_"))
    GUARD_DIR.mkdir(parents=True, exist_ok=True)
    (GUARD_DIR / "sitecustomize.py").write_text(ALLOWLIST_GUARD)
    os.chmod(GUARD_DIR, 0o755)
    os.chmod(GUARD_DIR / "sitecustomize.py", 0o644)


def _runner_env(work, **extra):
    """Environment of every launched program: the guard is loaded at start-up (PYTHONPATH ->
    sitecustomize.py), no user site-packages, single-threaded numerical libraries."""
    return {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(work), "PYTHONPATH": str(GUARD_DIR),
            "PYTHONNOUSERSITE": "1", "SETUPTOOLS_USE_DISTUTILS": "stdlib", "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", **extra}


def _probe(code, prefix, timeout=300):
    """Run python3 -c code as the runner in a fresh working directory, launched exactly like the solver.
    Returns (exit status, stderr tail)."""
    _kill_runner_processes()
    work = Path(tempfile.mkdtemp(prefix=prefix))
    logdir = Path(tempfile.mkdtemp(prefix="probelog_"))
    try:
        kwargs = {"start_new_session": True}
        if AS_ROOT:
            pw = pwd.getpwnam(RUNNER)
            os.chown(work, pw.pw_uid, pw.pw_gid)
            kwargs.update(user=RUNNER, group=RUNNER, extra_groups=[])
        with open(logdir / "stderr.log", "wb") as err:
            proc = subprocess.Popen(["python3", "-c", code], cwd=work, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=err, env=_runner_env(work),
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


ALLOWLIST_PROBE = r'''
import importlib, os, sys, sysconfig
bad = []
for name in ("json", "argparse", "decimal", "array", "select", "mmap", "numpy", "numpy.linalg", "numpy.fft"):
    try:
        importlib.import_module(name)
    except Exception as exc:
        bad.append(f"allowed {name} failed: {exc!r}")
import numpy as np
try:
    a = np.random.default_rng(1).standard_normal((200, 200))
    assert np.isfinite(np.linalg.solve(a @ a.T + 200 * np.eye(200), np.ones(200))).all()
    assert abs(np.fft.rfft(np.ones(8))[0] - 8) < 1e-12
except Exception as exc:
    bad.append(f"numpy use failed: {exc!r}")
site = sysconfig.get_paths()["purelib"]
tops = set()
for entry in os.listdir(site):
    if entry.endswith((".dist-info", ".egg-info", ".libs", ".pth")) or entry == "__pycache__":
        continue
    tops.add(entry.split(".")[0])
for name in sorted(tops - {"numpy"}):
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

# Exit status 0 = numpy and stdlib extension modules work, an executable mapping (mmap with PROT_EXEC) fails
# with a permission error, loading a copy of a system library with ctypes fails, and starting a program
# (subprocess, os.execv) fails with a permission error.
NATIVE_PROBE = r'''
import ctypes, errno, mmap, os, shutil, subprocess, sys
bad = []
import numpy as np, _decimal, array
if not np.allclose(np.ones((3, 3)) @ np.ones(3), 3.0):
    bad.append("numpy matmul wrong")
try:
    mmap.mmap(-1, 4096, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
    bad.append("executable anonymous mapping succeeded")
except PermissionError:
    pass
except OSError as exc:
    bad.append(f"executable mapping failed with {exc!r}, not a permission error")
src = next((p for p in ("/lib/x86_64-linux-gnu/libz.so.1", "/usr/lib/x86_64-linux-gnu/libz.so.1",
                        "/lib/aarch64-linux-gnu/libz.so.1", "/usr/lib/aarch64-linux-gnu/libz.so.1") if os.path.exists(p)), None)
if src is None:
    bad.append("no libz to copy")
else:
    shutil.copyfile(src, "copy_libz.so.1")
    try:
        ctypes.CDLL(os.path.abspath("copy_libz.so.1"))
        bad.append("a new native library was loaded")
    except OSError:
        pass
for how in ("subprocess", "execv"):
    try:
        if how == "subprocess":
            subprocess.run(["/bin/true"], check=False)
        else:
            os.execv("/bin/true", ["/bin/true"])
        bad.append(f"a program was started ({how})")
    except PermissionError:
        pass
    except OSError as exc:
        bad.append(f"{how} failed with {exc!r}, not a permission error")
if bad:
    print("\n".join(bad), file=sys.stderr)
sys.exit(1 if bad else 0)
'''


@pytest.fixture(scope="module")
def offline():
    """Before any submitted code runs: lock the reward directory, record what the runner owns, install the
    guard and the trusted problem modules, then run NET_PROBE as the runner under the no-network filter."""
    _lock_reward_dir()
    _record_preexisting()
    _install_guard()
    _install_problem()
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
def allowlist(offline):
    return _probe(ALLOWLIST_PROBE, "allowlist_")


@pytest.fixture(scope="module")
def native(offline):
    return _probe(NATIVE_PROBE, "native_")


def _is_number(x):
    """A JSON number (integer or decimal literal; float only for Infinity/NaN), never a bool or a string."""
    return isinstance(x, (int, float, decimal.Decimal)) and not isinstance(x, bool)


def _contract(results, ds):
    """The complete output contract, checked before any value is used: an output was produced; it is a JSON
    object with exactly the key k_eff; k_eff is a list with one entry per field of the dataset; every entry is a
    JSON number (not a string or a boolean), finite and strictly positive both as written and as the float that
    is compared. Returns the list as floats."""
    res, _wall, log = results[ds]
    assert res is not None, f"{ds}: program produced no usable output: {log}"
    assert isinstance(res, dict), f"{ds}: top-level JSON must be an object"
    assert set(res) == {"k_eff"}, f"{ds}: keys must be exactly ['k_eff'], got {sorted(res)}"
    vals = res["k_eff"]
    n = _n_fields(ds)
    assert isinstance(vals, list) and len(vals) == n, f"{ds}: k_eff must be a list of {n} numbers"
    for i, x in enumerate(vals):
        assert _is_number(x), f"{ds}: k_eff[{i}] must be a JSON number"
        assert math.isfinite(float(x)), f"{ds}: k_eff[{i}] is not finite"
        assert x > 0 and float(x) > 0.0, f"{ds}: k_eff[{i}] must be strictly positive"
    return [float(x) for x in vals]


@pytest.fixture(scope="module")
def results(offline):
    """One run per additional dataset, in order; (parsed output or None, wall seconds, log) per dataset."""
    if SOLVER_DIR.is_symlink() or not (SOLVER_DIR / ENTRY).is_file():
        return {ds: (None, 0.0, f"{SOLVER_DIR / ENTRY} missing") for ds in DATASETS}
    _expose_solver()
    try:
        out = {ds: _run(ds) for ds in DATASETS}
    finally:
        _kill_runner_processes()
        _purge_runner_state()
    if AS_ROOT:
        try:
            Path("/logs/verifier/runs.json").write_text(json.dumps(
                {ds: {"wall": w, "output": r} for ds, (r, w, _l) in out.items()}, default=str, indent=1))
        except OSError:
            pass
    return out


def test_graded_offline(offline):
    """The program runs without network access, as the instruction requires: every program the verifier
    launches gets the seccomp filter (_disable_network); NET_PROBE, launched exactly like the solver, must
    find every IPv4, IPv6 and packet socket refused with a permission error, a local AF_UNIX socket usable,
    io_uring_setup refused with a permission error, and no public endpoint reachable (exit status 0)."""
    meaning = {1: "a non-local socket could be created", 2: "a public endpoint was reached",
               3: "AF_UNIX refused or io_uring not refused with a permission error"}
    assert offline == 0, f"sandbox does not match the instruction: probe exit {offline} ({meaning.get(offline, 'probe failed')})"


def test_package_allowlist(allowlist):
    """Only Python 3.11's standard library and numpy can be imported: a probe launched exactly like the solver
    must be able to use the standard library and numpy and must get ModuleNotFoundError for every other
    package installed in the verifier image (pytest, pluggy, packaging, pip, ...)."""
    status, err = allowlist
    assert status == 0, f"package allowlist not enforced as stated (probe exit {status}):\n{err}"


def test_native_code_refused(native):
    """No native code beyond Python's and numpy's own libraries and no other programs: under the guard, an
    executable mapping fails with a permission error, a copied system library cannot be loaded with ctypes,
    and subprocess / os.execv fail with a permission error, while numpy and stdlib extension modules work."""
    status, err = native
    assert status == 0, f"native-code lock not enforced as stated (probe exit {status}):\n{err}"


def test_solver_present():
    """The deliverable /root/solver/amr_poisson3d.py exists (inside a real directory, not a link)."""
    assert not SOLVER_DIR.is_symlink() and (SOLVER_DIR / ENTRY).is_file(), f"missing {SOLVER_DIR / ENTRY}"


def test_solver_files():
    """/root/solver/ holds only Python source files (.py; directories allowed, no links or other files), at
    most SOLVER_MAX_BYTES bytes in total, as the instruction requires."""
    total, bad = 0, []
    for root, dirs, files in os.walk(SOLVER_DIR):
        for name in dirs + files:
            p = os.path.join(root, name)
            st = os.lstat(p)
            if stat.S_ISDIR(st.st_mode):
                continue
            if not stat.S_ISREG(st.st_mode) or not name.endswith(".py"):
                bad.append(p)
            total += st.st_size
    assert not bad, f"/root/solver/ may hold only .py files; found {bad[:5]}"
    assert total <= SOLVER_MAX_BYTES, f"/root/solver/ holds {total} bytes, more than {SOLVER_MAX_BYTES}"


@pytest.mark.parametrize("ds", DATASETS)
def test_output_contract(results, ds):
    """The run on this dataset exited with status 0 within CALL_TIMEOUT_SEC and wrote a JSON object with exactly
    the key k_eff: a list of one positive finite number per field, in file order (see _contract)."""
    _contract(results, ds)


@pytest.mark.parametrize("ds", DATASETS)
def test_k_eff(results, ds):
    """The output first passes the complete contract (_contract); then for every field the relative error of
    k_eff against the independently computed truth is at most TOL_KEFF."""
    vals = _contract(results, ds)
    bad = [(i, v, t) for i, (v, t) in enumerate(zip(vals, TRUTH[ds])) if not abs(v / t - 1.0) <= TOL_KEFF]
    assert not bad, f"{ds}: relative error above {TOL_KEFF} for fields " + ", ".join(
        f"{i} (k_eff {v:.10g}, truth {t:.10g}, error {abs(v / t - 1):.2e})" for i, v, t in bad)

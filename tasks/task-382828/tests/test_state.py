"""Verifier for rainfall-tail-shape-hidden-scale.

The submitted estimator (/root/estimator/estimate.py) is executed on hidden gauge records that
are drawn from the same family as the development records but with different shape parameters,
record lengths and scale processes. Its estimate is compared with the shape parameter xi each
record was simulated with (a planted constant of the generator, tests/generate_data.py, not an
estimate):
  * xi: absolute error at most TOL_XI
The task passes only if every hidden record passes.
Tolerance rule (README.md, Verification): TOL_XI is the smallest multiple of 0.005 that is at
least 1.25 x the reference's worst absolute error over the Monte Carlo replicates of the hidden
parameter sets (the arithmetic is written out in the README).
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
DATA_ROOT = Path(os.environ.get("RAINFALL_DATA_ROOT", "/tests/data"))
TRUTH = json.loads((DATA_ROOT / "ground_truth.json").read_text())
DATASETS = sorted(TRUTH)
CALL_TIMEOUT_SEC = 600
KEYS = ("xi",)

TOL_XI = 0.03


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
                    uids = next(line for line in fh if line.startswith("Uid:")).split()[1:]
                if any(int(u) == uid for u in uids):
                    found = True
                    os.kill(int(pid), signal.SIGKILL)
            except (OSError, StopIteration, ValueError):
                pass
        if not found:
            return
        time.sleep(0.2)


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
    """Run /root/estimator/estimate.py on one hidden gauge record as the unprivileged runner, in
    a fresh private working directory. Returns (parsed JSON or None, log)."""
    work = Path(tempfile.mkdtemp(prefix="rainfall_"))      # 0700
    data = work / "data"
    data.mkdir()
    # the hidden file is stored as hidden_<name> and handed over under the documented name
    shutil.copyfile(DATA_ROOT / dataset / "hidden_depths.csv", data / "depths.csv")
    os.chmod(data / "depths.csv", 0o444)
    os.chmod(data, 0o555)
    out = work / "out.json"
    kwargs = {"start_new_session": True}
    if AS_ROOT:
        pw = pwd.getpwnam(RUNNER)
        os.chown(work, pw.pw_uid, pw.pw_gid)               # writable by the runner only
        kwargs.update(user=RUNNER, group=RUNNER, extra_groups=[])
    cmd = ["python3", str(ESTIMATOR_DIR / ENTRY), "--data-dir", str(data), "--output", str(out)]
    try:
        proc = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=CALL_TIMEOUT_SEC,
                              env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(work),
                                   "NUMBA_CACHE_DIR": str(work / ".numba")}, **kwargs)
        log = f"exit={proc.returncode}\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}"
    except subprocess.TimeoutExpired:
        return None, f"timed out after {CALL_TIMEOUT_SEC} s"
    finally:
        _kill_runner_processes()
    if not out.is_file() or out.is_symlink():
        return None, "no output file written\n" + log
    try:
        return json.loads(out.read_text(), object_pairs_hook=_no_duplicate_keys), log
    except (ValueError, UnicodeDecodeError) as exc:          # JSONDecodeError is a ValueError
        return None, f"output is not valid JSON: {exc}\n" + log
    finally:
        shutil.rmtree(work, ignore_errors=True)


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
    if ESTIMATOR_DIR.is_symlink() or not ESTIMATOR_DIR.is_dir():
        return {ds: (None, f"{ESTIMATOR_DIR} must be a real directory") for ds in DATASETS}
    _expose_estimator()
    try:
        return {ds: _run(ds) for ds in DATASETS}
    finally:
        _kill_runner_processes()


def _is_number(x):
    """A JSON number: int or float, but not a bool (bool is a subclass of int) and not a string."""
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _contract(results, ds):
    """The complete output contract, checked in this order before any value is used: an output was
    produced; it is a JSON object with exactly the key xi; the value is a JSON number (int or
    float, never a string or a boolean, checked before any conversion); it is finite. Returns xi
    only if every check holds. The accuracy test calls this first, so no correctness comparison
    ever runs on a non-conforming artifact."""
    res, log = results[ds]
    assert res is not None, f"{ds}: estimator produced no usable output: {log}"
    assert isinstance(res, dict), f"{ds}: top-level JSON must be an object"
    assert set(res) == set(KEYS), (f"{ds}: keys must be exactly {sorted(KEYS)}; "
                                   f"missing {sorted(set(KEYS) - set(res))}, extra {sorted(set(res) - set(KEYS))}")
    assert _is_number(res["xi"]), f"{ds}: 'xi' must be a JSON number, got {res['xi']!r}"
    xi = float(res["xi"])
    assert math.isfinite(xi), f"{ds}: xi must be finite"
    return xi


def test_estimator_present():
    """The deliverable /root/estimator/estimate.py exists."""
    assert (ESTIMATOR_DIR / ENTRY).is_file(), f"missing {ESTIMATOR_DIR / ENTRY}"


@pytest.mark.parametrize("ds", DATASETS)
def test_output_contract(results, ds):
    """Output JSON is an object with exactly the key xi, whose value is a finite JSON number
    (strings and booleans are rejected); see _contract."""
    _contract(results, ds)


@pytest.mark.parametrize("ds", DATASETS)
def test_xi(results, ds):
    """The output first passes the complete contract (_contract); then the estimated shape
    parameter is within TOL_XI of the shape parameter the gauge record was simulated with."""
    xi = _contract(results, ds)
    true = TRUTH[ds]["xi"]
    assert abs(xi - true) <= TOL_XI, (
        f"{ds}: xi {xi:.4f}, abs error {abs(xi - true):.4f} > {TOL_XI}")

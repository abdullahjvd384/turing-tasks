"""Verifier for preferential-sampling-site-mean.

The submitted estimator (/root/estimator/estimate.py) is executed on hidden survey sites drawn from
the same generative family as the development sites but with different parameters. Its two
estimates are compared with the values computed from the simulated field (absolute error):
  |site_mean_hat - site_mean|     <= TOL["site_mean"]     site-average log-concentration
  |exceed_frac_hat - exceed_frac| <= TOL["exceed_frac"]   fraction of the site area above the action level
The task passes only if every hidden site passes both checks.
Tolerance derivation: README.md, section Verification (Monte Carlo calibration).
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
DATA_ROOT = Path(os.environ.get("PREFSAMP_DATA_ROOT", "/tests/data"))
TRUTH = json.loads((DATA_ROOT / "ground_truth.json").read_text())
DATASETS = sorted(TRUTH)
CALL_TIMEOUT_SEC = 600
FILES = ("samples.csv", "roads.csv", "site.json")
KEYS = ("site_mean", "exceed_frac")
TOL = {"site_mean": 0.125, "exceed_frac": 0.035}     # provisional, from the calibration (README, Verification)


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


def _run(dataset):
    """Run /root/estimator/estimate.py on one hidden dataset as the unprivileged runner, in a
    fresh private working directory. Returns (parsed JSON or None, log)."""
    work = Path(tempfile.mkdtemp(prefix="prefsamp_"))      # 0700
    data = work / "data"
    data.mkdir()
    # hidden files are stored as hidden_<name> and handed over under the documented names
    for name in FILES:
        shutil.copyfile(DATA_ROOT / dataset / f"hidden_{name}", data / name)
        os.chmod(data / name, 0o444)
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
        return json.loads(out.read_text()), log
    except json.JSONDecodeError as exc:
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


def _contract(results, ds):
    """The complete output contract for one hidden site; returns the two values as floats. Every test
    that compares an estimate with the truth calls this first, so no comparison is ever made on an
    output that violates the contract."""
    res, log = results[ds]
    assert res is not None, f"{ds}: estimator produced no usable output: {log}"
    assert isinstance(res, dict), f"{ds}: top-level JSON must be an object"
    assert set(res) == set(KEYS), f"{ds}: keys must be exactly {sorted(KEYS)}, got {sorted(res)}"
    for key in KEYS:
        v = res[key]
        # JSON types are checked before any conversion: numeric strings and booleans are rejected
        assert isinstance(v, (int, float)) and not isinstance(v, bool), f"{ds}: '{key}' must be a JSON number"
        assert math.isfinite(float(v)), f"{ds}: {key} = {v} is not finite"
    assert 0.0 <= float(res["exceed_frac"]) <= 1.0, f"{ds}: exceed_frac = {res['exceed_frac']} is not in [0, 1]"
    return {key: float(res[key]) for key in KEYS}


def test_estimator_present():
    """The deliverable /root/estimator/estimate.py exists."""
    assert (ESTIMATOR_DIR / ENTRY).is_file(), f"missing {ESTIMATOR_DIR / ENTRY}"


@pytest.mark.parametrize("ds", DATASETS)
def test_output_contract(results, ds):
    """Output JSON is an object with exactly the keys 'site_mean' and 'exceed_frac'; each is a finite
    JSON number (not a string or a boolean), and exceed_frac lies in [0, 1]."""
    _contract(results, ds)


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("ds", DATASETS)
def test_estimate(results, ds, key):
    """After the complete output contract holds, each estimate is within its fixed absolute tolerance of
    the value computed from the simulated field (site_mean: the average of the true log-concentration
    over the site; exceed_frac: the fraction of the site area where it exceeds the action level)."""
    v = _contract(results, ds)[key]
    true = TRUTH[ds][key]
    assert abs(v - true) <= TOL[key], (
        f"{ds}: {key} = {v:.4f}, abs error {abs(v - true):.4f} exceeds the tolerance {TOL[key]}")

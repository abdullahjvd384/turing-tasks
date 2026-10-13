"""Verifier for tully-fisher-malmquist-calibration.

The submitted estimator (/root/estimator/estimate.py) is executed on hidden flux-limited galaxy
surveys drawn from the same family as the development surveys but with different parameters.
Its estimates of the forward Tully-Fisher relation M = zero_point + slope * (eta - 2.5) and of
the scatter about it are compared with the generating values (known by construction):
  * zero_point within TOL_ZP magnitudes (absolute error)
  * slope within TOL_SLOPE magnitudes per dex (absolute error)
  * scatter_quantiles: the 10th and 90th percentiles of M - (a + b (eta - 2.5)) at true
    eta = 2.35, 2.55 and 2.75, each within the TOL_Q magnitudes of its row (absolute error)
The task passes only if every hidden survey passes every check.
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
DATA_ROOT = Path(os.environ.get("TF_DATA_ROOT", "/tests/data"))
TRUTH = json.loads((DATA_ROOT / "ground_truth.json").read_text())
SURVEYS = sorted(TRUTH)
CALL_TIMEOUT_SEC = 600
KEYS = ("zero_point", "slope", "scatter_quantiles")
QUANTILE_ETAS = (2.35, 2.55, 2.75)     # true line widths of the rows of scatter_quantiles

TOL_ZP = 0.03
TOL_SLOPE = 0.13
TOL_Q = (0.15, 0.15, 0.15)              # per row of scatter_quantiles (eta = 2.35, 2.55, 2.75)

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


def _run(survey):
    """Run /root/estimator/estimate.py on one hidden survey as the unprivileged runner, in a
    fresh private working directory. Returns (parsed JSON or None, log)."""
    work = Path(tempfile.mkdtemp(prefix="tf_"))            # 0700
    data = work / "data"
    data.mkdir()
    # hidden files are stored as hidden_<name> and handed over under the documented names
    for name in ("galaxies.csv", "survey.json"):
        shutil.copyfile(DATA_ROOT / survey / f"hidden_{name}", data / name)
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
        return {s: (None, f"{ESTIMATOR_DIR} must be a real directory") for s in SURVEYS}
    _expose_estimator()
    try:
        return {s: _run(s) for s in SURVEYS}
    finally:
        _kill_runner_processes()


def _is_number(x):
    """A JSON number: int or float, but not a bool (bool is a subclass of int) and not a string."""
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _contract(results, s):
    """The complete output contract of one hidden survey, checked before any numeric use and
    before every accuracy check: the output is a JSON object with exactly the keys zero_point,
    slope and scatter_quantiles; zero_point and slope are finite JSON numbers; scatter_quantiles
    is a list of 3 lists of 2 finite JSON numbers. Numeric strings, booleans, extra or missing
    keys and wrongly shaped values are rejected. Returns (zero_point, slope, quantiles)."""
    res, log = results[s]
    assert res is not None, f"{s}: estimator produced no usable output: {log}"
    assert isinstance(res, dict), f"{s}: top-level JSON must be an object"
    expected = set(KEYS)
    assert set(res) == expected, (f"{s}: keys must be exactly {sorted(expected)}; "
                                  f"missing {sorted(expected - set(res))}, extra {sorted(set(res) - expected)}")
    for k in ("zero_point", "slope"):
        assert _is_number(res[k]), f"{s}: {k} must be a JSON number, got {res[k]!r}"
        assert math.isfinite(res[k]), f"{s}: {k} must be finite, got {res[k]!r}"
    q = res["scatter_quantiles"]
    shaped = (isinstance(q, list) and len(q) == len(QUANTILE_ETAS)
              and all(isinstance(r, list) and len(r) == 2 for r in q))
    assert shaped, f"{s}: scatter_quantiles must be a list of 3 lists of 2 numbers, got {q!r}"
    assert all(_is_number(x) for r in q for x in r), f"{s}: scatter_quantiles entries must be JSON numbers, got {q!r}"
    assert all(math.isfinite(x) for r in q for x in r), f"{s}: scatter_quantiles entries must be finite, got {q!r}"
    return float(res["zero_point"]), float(res["slope"]), [[float(x) for x in r] for r in q]


def test_estimator_present():
    """The deliverable /root/estimator/estimate.py exists."""
    assert (ESTIMATOR_DIR / ENTRY).is_file(), f"missing {ESTIMATOR_DIR / ENTRY}"


@pytest.mark.parametrize("s", SURVEYS)
def test_output_contract(results, s):
    """The estimator ran within the time limit on this hidden survey and wrote a JSON object with
    exactly the keys zero_point, slope (finite JSON numbers) and scatter_quantiles (a list of 3
    lists of 2 finite JSON numbers); strings and booleans are rejected before any conversion."""
    _contract(results, s)


@pytest.mark.parametrize("s", SURVEYS)
def test_zero_point(results, s):
    """The output satisfies the contract and the zero-point (mean absolute magnitude of the parent
    population at true log W = 2.5) is within TOL_ZP of the generating value."""
    zp, _, _ = _contract(results, s)
    truth = TRUTH[s]["zero_point"]
    assert abs(zp - truth) <= TOL_ZP, f"{s}: zero_point {zp:.4f}, abs error {abs(zp - truth):.4f} > {TOL_ZP}"


@pytest.mark.parametrize("s", SURVEYS)
def test_slope(results, s):
    """The output satisfies the contract and the slope of the mean absolute magnitude against
    true log W is within TOL_SLOPE of the generating value."""
    _, sl, _ = _contract(results, s)
    truth = TRUTH[s]["slope"]
    assert abs(sl - truth) <= TOL_SLOPE, f"{s}: slope {sl:.4f}, abs error {abs(sl - truth):.4f} > {TOL_SLOPE}"


@pytest.mark.parametrize("s", SURVEYS)
def test_scatter_quantiles(results, s):
    """The output satisfies the contract and the 10th and 90th percentiles of the scatter
    M - (a + b (eta - 2.5)) in the population at true eta = 2.35 (first row), eta = 2.55 (second
    row) and eta = 2.75 (third row) are each within the tolerance of their row, TOL_Q[row], of the
    true values."""
    _, _, q = _contract(results, s)
    truth = TRUTH[s]["scatter_quantiles"]
    errs = [(abs(q[i][j] - truth[i][j]) / TOL_Q[i], abs(q[i][j] - truth[i][j]), i, j)
            for i in range(len(QUANTILE_ETAS)) for j in range(2)]
    ratio, err, i, j = max(errs)
    eta = QUANTILE_ETAS[i]; pct = (10, 90)[j]
    assert all(e <= TOL_Q[r] for _, e, r, _ in errs), (
        f"{s}: {pct}th percentile of the scatter at eta = {eta}: {q[i][j]:.4f}, abs error {err:.4f} > {TOL_Q[i]}")

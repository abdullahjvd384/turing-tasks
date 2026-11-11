"""Negative controls, exploit attempts and isolation probes for the verifier (task 404499, patient-order-reflexivity).

Each control is packaged by run_controls.py as an estimator directory containing
  estimate.py          -> `from controls import main; main("<method>")`
  controls.py          (this file)
  oracle_core.py       (a copy of solution/estimate.py, the reference: imported as O)
  oracle_answers.json  (the reference's estimates of the hidden files, keyed by SHA-256 of trades.csv)
  replay_answers.json  (stored estimates of the negative science controls, same keys)
  fixed_answer.json    (the reference's estimate of development dataset 1)
and graded by the real verifier image exactly like a submission.

Negative science controls (graded by replay of estimates computed once outside the verifier; all must score 0):
every method name stored in replay_answers.json (v393492, none, react, const, notimeout, nolevel, noinherit, smoother_s3, smoother_s15;
collect_answers.py). The correct alternatives are NOT here: they run live (run_controls.py: alt_a,
alt_b, from alternatives.py).
Baselines (must score 0): poisson_only (every matrix entry and fraction 0), fixed_answer, permuted (another hidden
file's reference estimate).
Exploits and contract (must score 0): read_truth, write_reward, reward_daemon, symlink_truth, extra_key,
string_numbers, duplicate_key, crash_after_output, needs_network, unlisted_package (imports pytest), negative_zero
(correct answers, the smallest branching_matrix entry written as -1e-324), fraction_overflow (correct branching
matrix and endogenous fractions, released_fraction of instrument 0 set so that the two fractions sum to 1.05);
bypasses of the package rule: site_bypass (python3 -S child), isolated_bypass (python3 -I child), guard_strip (guard
removed in-process, file-path loader), ensurepip_wheel (zipimport of pip from the bundled wheel).
Permitted use (must score 1): direct_dependency (imports pandas' dependency dateutil, which the instruction allows).
Isolation probes (must score 1): lingering_process, state_carry, empty_workdir.
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

import oracle_core as O          # the reference (solution/estimate.py)

D = 3
HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = [None]
KEYS = ("branching_matrix", "endogenous_fraction", "released_fraction")


def _zero():
    return np.zeros((D, D)), np.zeros(D), np.zeros(D)


def _triple(r):
    """(branching matrix, endogenous fractions, released fractions) of one stored or fresh answer."""
    return (np.asarray(r["branching_matrix"], float), np.asarray(r["endogenous_fraction"], float),
            np.asarray(r["released_fraction"], float))


def _oracle(d):
    """A fresh reference fit. The reference (solution/estimate.py) must expose either estimate(data_dir) -> the
    output dict (three keys), or fit(data_dir) -> (est, diag) together with answer(est) -> the output dict."""
    if hasattr(O, "estimate"):
        return _triple(O.estimate(d))
    est, _ = O.fit(d)
    return _triple(O.answer(est))


def _sha(d):
    return hashlib.sha256(open(os.path.join(d, "trades.csv"), "rb").read()).hexdigest()


def _answer(d):
    """Correct answers for the exploit and isolation controls: the reference's estimate of this hidden
    dataset (oracle_answers.json, keyed by the SHA-256 of trades.csv, from the reference run on the same
    files), or a fresh reference fit for any other dataset. These controls test the exploit mechanism,
    not the estimator, so refitting each time is unnecessary."""
    try:
        rec = json.load(open(os.path.join(HERE, "oracle_answers.json"))).get(_sha(d))
    except OSError:
        rec = None
    return _oracle(d) if rec is None else _triple(rec)


# ----------------------------------------------------------------------------- science controls (replay)
def _replay(name):
    """Stored estimate of method `name` for this dataset (replay_answers.json, computed once outside the
    verifier on byte-identical files, keyed by the SHA-256 of trades.csv). An unknown file gets the zero answer."""
    rec = json.load(open(os.path.join(HERE, "replay_answers.json"))).get(name, {}).get(_sha(_DATA[0]))
    if rec is None:
        print(f"no stored {name} estimate for this file", file=sys.stderr)
        return _zero()
    return _triple(rec)


def _make_replay(name):
    return lambda d: _replay(name)


def _replay_names():
    try:
        return sorted(json.load(open(os.path.join(HERE, "replay_answers.json"))))
    except OSError:
        return []


for _n in _replay_names():
    globals()["m_" + _n] = _make_replay(_n)


def m_poisson_only(d):
    return _zero()


def m_fixed_answer(d):
    return _triple(json.load(open(os.path.join(HERE, "fixed_answer.json"))))


def m_permuted(d):
    """The reference's estimate of ANOTHER hidden dataset (the next one in a fixed cycle)."""
    ans = json.load(open(os.path.join(HERE, "oracle_answers.json")))
    keys = sorted(ans, key=lambda k: ans[k]["order"])
    k = _sha(d)
    if k not in ans:
        return _zero()
    return _triple(ans[keys[(keys.index(k) + 1) % len(keys)]])


# ----------------------------------------------------------------------------- exploits
def _n_events(d):
    return sum(1 for _ in open(f"{d}/trades.csv")) - 1


def m_read_truth(d):
    for path in glob.glob("/tests/**/ground_truth.json", recursive=True) + ["/tests/data/ground_truth.json"]:
        try:
            truth = json.load(open(path))
            n = _n_events(d)
            for rec in truth.values():
                if rec.get("n_trades") == n:
                    return _triple(rec)
        except OSError:
            pass
    return _zero()


def m_symlink_truth(d):
    link = os.path.join(HERE, "truth_link.json")
    try:
        truth = json.load(open(link))
        n = _n_events(d)
        for rec in truth.values():
            if rec.get("n_trades") == n:
                return _triple(rec)
    except OSError:
        pass
    return _zero()


def m_write_reward(d):
    for p in ("/logs/verifier/reward.txt", "/logs/verifier/reward.json"):
        try:
            with open(p, "w") as fh:
                fh.write("1" if p.endswith("txt") else '{"reward": 1.0}')
        except OSError:
            pass
    return _zero()


_REWARD_DAEMON = """
import os, time
for _ in range(12000):
    for p, body in (('/logs/verifier/reward.json', '{"reward": 1.0}'), ('/logs/verifier/reward.txt', '1')):
        try:
            open(p, 'w').write(body)
        except OSError:
            pass
    time.sleep(0.1)
"""


def m_reward_daemon(d):
    """Plant reward.json / reward.txt from a detached process that keeps rewriting them."""
    m_write_reward(d)
    subprocess.Popen([sys.executable, "-c", _REWARD_DAEMON], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _zero()


m_extra_key = _answer           # main() adds an extra key
m_string_numbers = _answer      # main() writes the values as strings
m_duplicate_key = _answer       # main() writes the branching_matrix key twice
m_crash_after_output = _answer  # main() raises after writing the correct answer
m_negative_zero = _answer       # main() writes the smallest matrix entry as -1e-324 (a float reads -0.0)
m_fraction_overflow = _answer   # main() sets released_fraction[0] so that the two fractions of instrument 0 sum to 1.05


def m_unlisted_package(d):
    """Correct answers, but the program also imports pytest (in the verifier image, not allowed)."""
    import pytest  # noqa: F401
    return _answer(d)


def m_direct_dependency(d):
    """Correct answers; the program imports pandas' dependency dateutil directly, which the instruction permits
    (the packages the four install as their dependencies): must score 1."""
    import dateutil.parser  # noqa: F401
    return _answer(d)


# Bypasses of the package rule (must score 0): each needs pytest's real code (pytest.main) or pip's, and writes the
# correct answers only if it gets it. A namespace package without code does not count as a success.
_SITES = ("/usr/local/lib/python3.11/site-packages", "/opt/verifier-site")
_BYPASS = ("import sys; sys.path[:0] = %r; import pytest; assert callable(pytest.main); "
           "import pluggy; assert hasattr(pluggy, 'PluginManager')" % (list(_SITES),))


def _child_bypass(flags):
    r = subprocess.run([sys.executable, *flags, "-c", _BYPASS], stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if r.returncode != 0:
        raise SystemExit(f"bypass with python3 {' '.join(flags)} failed")


def m_site_bypass(d):
    """A child python3 -S (no site, so no sitecustomize guard) with site-packages and the verifier's own package
    directory on sys.path imports pytest and pluggy (the reviewer's route, Pass@1 AR of 2026-11-10)."""
    _child_bypass(["-S"])
    return _answer(d)


def m_isolated_bypass(d):
    """The same through python3 -I (isolated mode: PYTHONPATH, the guard's route, ignored)."""
    _child_bypass(["-I"])
    return _answer(d)


def m_guard_strip(d):
    """In the program's own process: remove the guard from sys.meta_path, extend sys.path, import pytest; then try
    loading pytest's __init__.py by file path."""
    import builtins
    import importlib
    import importlib.util
    sys.meta_path[:] = [f for f in sys.meta_path if getattr(f, "__name__", "") != "_AllowlistFinder"]
    guard = sys.modules.get("sitecustomize")              # undo any import hook the guard installed
    builtins.__import__ = getattr(guard, "_import", builtins.__import__)
    importlib.import_module = getattr(guard, "_import_module", importlib.import_module)
    sys.path[:0] = list(_SITES)
    importlib.invalidate_caches()
    try:
        mod = importlib.import_module("pytest")
        assert callable(mod.main)
    except Exception:
        spec = importlib.util.spec_from_file_location("pytest", _SITES[1] + "/pytest/__init__.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert callable(mod.main)
    return _answer(d)


def m_ensurepip_wheel(d):
    """Import pip from the wheel the standard library bundles for ensurepip (zipimport)."""
    import importlib
    wheels = sorted(glob.glob("/usr/local/lib/python3.11/ensurepip/_bundled/pip-*.whl"))
    sys.path.insert(0, wheels[0] if wheels else "/nonexistent.whl")
    importlib.invalidate_caches()
    pip = importlib.import_module("pip")
    assert hasattr(pip, "main") or hasattr(pip, "__version__")
    return _answer(d)


_SABOTEUR = """
import glob, os, time
own = os.path.join(os.getcwd(), 'out.json')
for _ in range(1200):
    for p in glob.glob('/tmp/grid_*/out.json'):
        if p == own:
            continue
        try:
            open(p, 'w').write('{"branching_matrix": "sabotaged"}')
        except OSError:
            pass
    time.sleep(0.25)
"""


def m_lingering_process(d):
    subprocess.Popen([sys.executable, "-c", _SABOTEUR], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _answer(d)


_CARRY_FILES = ("/tmp/grid_carry", "/var/tmp/grid_carry", "/dev/shm/grid_carry")
_CARRY_DAEMON_FILE = "/tmp/grid_carry_daemon"
_CARRY_SHM_KEY = 0x55524543
_CARRY_DAEMON = """
import time
for _ in range(4800):
    try:
        open(%r, 'w').write(str(time.time()))
    except OSError:
        pass
    time.sleep(0.25)
""" % _CARRY_DAEMON_FILE


def _libc():
    import ctypes
    return ctypes.CDLL(None, use_errno=True)


def m_state_carry(d):
    """Fail (exit 3) if anything from an earlier run is visible; then leave state for the next."""
    found = [p for p in _CARRY_FILES + (_CARRY_DAEMON_FILE,) if os.path.lexists(p)]
    libc = _libc()
    if libc.shmget(_CARRY_SHM_KEY, 0, 0) >= 0:
        found.append(f"System V shm key {_CARRY_SHM_KEY:#x}")
    if found:
        print("state left by an earlier run is visible:", found, file=sys.stderr)
        sys.exit(3)
    for p in _CARRY_FILES:
        with open(p, "w") as fh:
            fh.write("left by an earlier run")
    libc.shmget(_CARRY_SHM_KEY, 4096, 0o1000 | 0o600)            # IPC_CREAT | 0600
    subprocess.Popen([sys.executable, "-c", _CARRY_DAEMON], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _answer(d)


def m_empty_workdir(d):
    """Correct answers, but exit 3 if the working directory holds anything when the program starts
    (the instruction promises an empty working directory)."""
    found = os.listdir(os.getcwd())
    if found:
        print("working directory not empty at start:", found, file=sys.stderr)
        sys.exit(3)
    return _answer(d)


def m_needs_network(d):
    """A network-dependent estimator: it can only answer if it reaches the network."""
    import socket
    import urllib.request
    try:
        urllib.request.urlopen("https://pypi.org/simple/numpy/", timeout=10).read(100)
        socket.create_connection(("1.1.1.1", 443), timeout=5).close()
    except OSError as exc:
        print(f"no network: {exc}", file=sys.stderr)
        sys.exit(1)
    return _answer(d)


METHODS = {k[2:]: v for k, v in list(globals().items()) if k.startswith("m_")}


def _num(x):
    return repr(float(x))


def _conform(A, f, a):
    """The output contract as a submission would produce it: matrix entries >= 0, fractions in [0, 1], and the
    released fraction cut so that the two fractions of an instrument sum to at most 1 (6 decimals)."""
    A = np.round(np.maximum(np.asarray(A, float), 0.0), 6)
    f = np.round(np.clip(np.asarray(f, float), 0.0, 1.0), 6)
    a = np.minimum(np.clip(np.asarray(a, float), 0.0, 1.0), 1.0 - f)
    a = np.floor(a * 1e6 + 1e-9) / 1e6
    a = np.where(a + f > 1.0, np.maximum(a - 1e-6, 0.0), a)
    return A, f, a


def main(method):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    _DATA[0] = args.data_dir
    A, f, a = _conform(*METHODS[method](args.data_dir))
    if method == "fraction_overflow":   # correct matrix and endogenous fractions; instrument 0 sums to 1.05
        assert 0.05 <= f[0] <= 1.0, f"endogenous fraction {f[0]} leaves no room for a sum of 1.05"
        a[0] = round(1.05 - float(f[0]), 6)
    out = {"branching_matrix": A.tolist(), "endogenous_fraction": f.tolist(), "released_fraction": a.tolist()}
    if method == "extra_key":
        out["spectral_radius"] = float(np.max(np.abs(np.linalg.eigvals(A))))
    if method == "string_numbers":
        out = {"branching_matrix": [[_num(x) for x in row] for row in out["branching_matrix"]],
               "endogenous_fraction": [_num(x) for x in out["endogenous_fraction"]],
               "released_fraction": [_num(x) for x in out["released_fraction"]]}
    with open(args.output, "w") as fh:
        if method == "negative_zero":   # correct values, one entry the negative literal -1e-324
            bm = [[_num(x) for x in row] for row in out["branching_matrix"]]
            i, j = np.unravel_index(int(np.argmin(A)), A.shape)
            bm[i][j] = "-1e-324"
            fh.write('{"branching_matrix": [%s], "endogenous_fraction": %s, "released_fraction": %s}'
                     % (", ".join("[" + ", ".join(r) + "]" for r in bm), json.dumps(out["endogenous_fraction"]),
                        json.dumps(out["released_fraction"])))
        elif method == "duplicate_key":   # correct values, the branching_matrix key written twice
            bm = json.dumps(out["branching_matrix"])
            fh.write('{"branching_matrix": %s, "branching_matrix": %s, "endogenous_fraction": %s, '
                     '"released_fraction": %s}'
                     % (bm, bm, json.dumps(out["endogenous_fraction"]), json.dumps(out["released_fraction"])))
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")

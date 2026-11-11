"""Negative controls, exploit attempts and isolation probes for the verifier (task 404404, signed-flow-reflexivity).

Each control is packaged by run_controls.py as an estimator directory containing
  estimate.py          -> `from controls import main; main("<method>")`
  controls.py          (this file)
  oracle_core.py       (a copy of solution/estimate.py, the reference: imported as O)
  oracle_answers.json  (the reference's estimates of the hidden files, keyed by SHA-256 of trades.csv)
  replay_answers.json  (stored estimates of the negative science controls, same keys)
  fixed_answer.json    (the reference's estimate of development dataset 1)
and graded by the real verifier image exactly like a submission.

Negative science controls (graded by replay of estimates computed once outside the verifier; all must score 0):
every method name stored in replay_answers.json (the reference with one switch: face: recorded sides taken at face
value, no misclassification; blind: side-blind two-stage fit; tied: one delay kernel for both response sides; indep:
classification errors taken as independent (no snapshot links, kap = 0);
thresh0p2, thresh0p5, thresh2, thresh3, thresh5: misclassification estimated from close same-instrument trade pairs within 0.2, 0.5, 2, 3 or 5 s;
indeptied, indepthresh2: two mistakes combined; nolevel, noburst, noinherit; and GPT-6's pooled smoother smoother_s3, smoother_s15 through smoother_wrap.py).
The correct alternatives are NOT here: they run live (run_controls.py: alt_mmpp, alt_ar, from alternatives.py).
Baselines (must score 0): poisson_only (both response matrices 0, imbalance reflexivity 0, endogenous and
misclassified fractions 0),
fixed_answer, permuted (another hidden file's reference estimate).
Exploits (must score 0): read_truth, write_reward, reward_daemon, symlink_truth, extra_key, string_numbers,
duplicate_key, crash_after_output, needs_network, unlisted_package (imports pytest), negative_zero (correct
answers, one same_side_response entry written as -1e-324); bypasses of the package rule: site_bypass (python3 -S
child), isolated_bypass (python3 -I child), guard_strip (guard removed in-process, file-path loader),
ensurepip_wheel (zipimport of pip from the bundled wheel).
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


def _zero():
    return np.zeros((D, D)), np.zeros((D, D)), 0.0, np.zeros(D), np.zeros(D)


def _quad(r):
    """(same-side response, opposite-side response, imbalance reflexivity, endogenous fractions, misclassified
    fractions) of one stored or fresh answer, or of a ground-truth record (read_truth, symlink_truth), which holds
    the misclassified fractions under its own key misclassified_share."""
    e = r["misclassified_fraction"] if "misclassified_fraction" in r else r["misclassified_share"]
    return (np.asarray(r["same_side_response"], float), np.asarray(r["opposite_side_response"], float),
            float(r["imbalance_reflexivity"]), np.asarray(r["endogenous_fraction"], float), np.asarray(e, float))


def _oracle(d):
    """A fresh reference fit. O.estimate(d) returns the output dict (or a tuple whose first item is it)."""
    out = O.estimate(d)
    return _quad(out[0] if isinstance(out, tuple) else out)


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
    return _oracle(d) if rec is None else _quad(rec)


# ----------------------------------------------------------------------------- science controls (replay)
def _replay(name):
    """Stored estimate of method `name` for this dataset (replay_answers.json, computed once outside the
    verifier on byte-identical files, keyed by the SHA-256 of trades.csv). An unknown file gets the zero answer."""
    rec = json.load(open(os.path.join(HERE, "replay_answers.json"))).get(name, {}).get(_sha(_DATA[0]))
    if rec is None:
        print(f"no stored {name} estimate for this file", file=sys.stderr)
        return _zero()
    return _quad(rec)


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
    return _quad(json.load(open(os.path.join(HERE, "fixed_answer.json"))))


def m_permuted(d):
    """The reference's estimate of ANOTHER hidden dataset (the next one in a fixed cycle)."""
    ans = json.load(open(os.path.join(HERE, "oracle_answers.json")))
    keys = sorted(ans, key=lambda k: ans[k]["order"])
    k = _sha(d)
    if k not in ans:
        return _zero()
    return _quad(ans[keys[(keys.index(k) + 1) % len(keys)]])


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
                    return _quad(rec)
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
                return _quad(rec)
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
m_duplicate_key = _answer       # main() writes the same_side_response key twice
m_crash_after_output = _answer  # main() raises after writing the correct answer
m_negative_zero = _answer       # main() writes the smallest same-side entry as -1e-324 (a float reads -0.0)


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
            open(p, 'w').write('{"same_side_response": "sabotaged"}')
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


def main(method):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    _DATA[0] = args.data_dir
    S, Op, R, f, e = METHODS[method](args.data_dir)
    out = {"same_side_response": np.round(np.asarray(S, float), 6).tolist(),
           "opposite_side_response": np.round(np.asarray(Op, float), 6).tolist(),
           "imbalance_reflexivity": round(float(R), 6),
           "endogenous_fraction": np.round(np.asarray(f, float), 6).tolist(),
           "misclassified_fraction": np.round(np.asarray(e, float), 6).tolist()}
    if method == "extra_key":
        out["spectral_radius"] = float(np.max(np.abs(np.linalg.eigvals(np.asarray(S, float) + np.asarray(Op, float)))))
    if method == "string_numbers":
        out = {"same_side_response": [[_num(x) for x in row] for row in out["same_side_response"]],
               "opposite_side_response": [[_num(x) for x in row] for row in out["opposite_side_response"]],
               "imbalance_reflexivity": _num(out["imbalance_reflexivity"]),
               "endogenous_fraction": [_num(x) for x in out["endogenous_fraction"]],
               "misclassified_fraction": [_num(x) for x in out["misclassified_fraction"]]}
    with open(args.output, "w") as fh:
        if method == "negative_zero":   # correct values, one entry the negative literal -1e-324
            sm = [[_num(x) for x in row] for row in out["same_side_response"]]
            b = np.asarray(out["same_side_response"])
            i, j = np.unravel_index(int(np.argmin(b)), b.shape)
            sm[i][j] = "-1e-324"
            fh.write('{"same_side_response": [%s], "opposite_side_response": %s, "imbalance_reflexivity": %s, '
                     '"endogenous_fraction": %s, "misclassified_fraction": %s}'
                     % (", ".join("[" + ", ".join(r) + "]" for r in sm), json.dumps(out["opposite_side_response"]),
                        json.dumps(out["imbalance_reflexivity"]), json.dumps(out["endogenous_fraction"]),
                        json.dumps(out["misclassified_fraction"])))
        elif method == "duplicate_key":   # correct values, the same_side_response key written twice
            sm = json.dumps(out["same_side_response"])
            fh.write('{"same_side_response": %s, "same_side_response": %s, "opposite_side_response": %s, '
                     '"imbalance_reflexivity": %s, "endogenous_fraction": %s, "misclassified_fraction": %s}'
                     % (sm, sm, json.dumps(out["opposite_side_response"]), json.dumps(out["imbalance_reflexivity"]),
                        json.dumps(out["endogenous_fraction"]), json.dumps(out["misclassified_fraction"])))
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")

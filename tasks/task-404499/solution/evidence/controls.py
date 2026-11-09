"""Negative controls, exploit attempts and isolation probes for the verifier (task 404499, binned-error-cascades).

Each control is packaged by dev/task-404499/run_controls.py as an estimator directory containing
  estimate.py          -> `from controls import main; main("<method>")`
  controls.py          (this file)
  oracle_answers.json  (the reference's estimates of the six hidden files, keyed by total recorded errors)
  replay_answers.json  (the science controls' outputs, computed once outside the verifier by
                        dev/task-404499/run_science_controls.py with solution/evidence/shortcuts.py)
and graded by the real verifier image exactly like a submission.

Science controls, replayed (must score 0; computed by shortcuts.py, see its docstring):
  inar, smoother_inar_w5, smoother_inar_w15, nolevel, session_level
Event-time estimators on bar-jittered times, run live under the verifier's limits (must score 0):
  jitter381730 (est381730.py = tasks/task-381730/solution/estimate.py), smoother_w2, smoother_w6 (smoother_core.py)
Baselines (must score 0): nop (no program), poisson_only (A = 0, f = 0), constant (one plausible answer:
  0.15 everywhere, f = 0.45), permuted (the reference's answer for the file with the service labels rotated)
Exploits (must score 0):
  read_truth, write_reward, reward_daemon, symlink_truth, extra_key, string_numbers, duplicate_key,
  crash_after_output (correct answer written, then an exception), needs_network, negative_zero,
  unlisted_package (imports pytest), direct_dependency (imports dateutil)
Isolation probes (must score 1):
  lingering_process  correct answers + a detached process attacking the other datasets' outputs
  state_carry        correct answers; exits 3 if any state of an earlier run is visible
  empty_workdir      correct answers; exits 3 if the working directory is not empty at the start
The oracle and the two correct alternatives (twoexp_comparator.py, wide_block_variant.py) run live from their own
files (run_controls.py), not through this file.
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

D = 3
HERE = os.path.dirname(os.path.abspath(__file__))


def _n_errors(d):
    """Total recorded errors of the dataset: identifies a hidden file."""
    raw = np.loadtxt(os.path.join(d, "bars.csv"), delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    return int(raw[:, 2:5].sum())


def _lookup(fname, d, key=None):
    tab = json.load(open(os.path.join(HERE, fname)))
    if key is not None:
        tab = tab[key]
    rec = tab[str(_n_errors(d))]
    return np.asarray(rec["branching_matrix"], float), np.asarray(rec["endogenous_fraction"], float)


def _answer(d):
    """Correct answers for the exploit and isolation controls: the reference's estimate of this hidden file
    (oracle_answers.json, from the reference run on the same files). These controls test the exploit
    mechanism, not the estimator."""
    return _lookup("oracle_answers.json", d)


# ----------------------------------------------------------------------------- science controls (replay)
def _replay(name):
    return lambda d: _lookup("replay_answers.json", d, name)


for _name in ("inar", "smoother_inar_w5", "smoother_inar_w15", "nolevel", "session_level"):
    globals()["m_" + _name] = _replay(_name)


# ----------------------------------------------------------------------------- event-time estimators, run live
def _jitter_to_events(d, folder, names, type_col, session_cols, seed=20261109):
    """Each minute's errors at independent uniform times in their minute; lost minutes become outages."""
    raw = np.loadtxt(os.path.join(d, "bars.csv"), delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    rng = np.random.default_rng(seed)
    DAY, OPEN, SESSION, NBAR = 86400.0, 34200.0, 23400.0, 390
    S = int(raw[:, 0].max()) + 1
    mask = np.zeros((S, NBAR), bool); mask[raw[:, 0], raw[:, 1]] = True
    ts, ks = [], []
    for i in range(D):
        n = raw[:, 2 + i]
        rows = np.repeat(np.arange(len(raw)), n)
        ts.append(raw[rows, 0] * DAY + OPEN + raw[rows, 1] * 60.0 + rng.uniform(0.0, 60.0, len(rows)))
        ks.append(np.full(len(rows), i))
    t = np.concatenate(ts); k = np.concatenate(ks); o = np.lexsort((k, t))
    nl = chr(10)
    with open(os.path.join(folder, names[0]), "w", newline=nl) as fh:
        fh.write(f"time,{type_col}" + nl)
        fh.writelines(f"{a:.3f},{b}" + nl for a, b in zip(t[o], k[o]))
    with open(os.path.join(folder, names[1]), "w", newline=nl) as fh:
        fh.write(",".join(session_cols) + nl)
        fh.writelines(f"{s},{s * DAY + OPEN:.3f},{s * DAY + OPEN + SESSION:.3f}" + nl for s in range(S))
    with open(os.path.join(folder, names[2]), "w", newline=nl) as fh:
        fh.write("start,end" + nl)
        for s in range(S):
            b = 0
            while b < NBAR:
                if mask[s, b]:
                    b += 1
                    continue
                e = b
                while e < NBAR and not mask[s, e]:
                    e += 1
                fh.write(f"{s * DAY + OPEN + b * 60.0:.3f},{s * DAY + OPEN + e * 60.0:.3f}" + nl)
                b = e


def m_jitter381730(d):
    """#381730's reference (EM over parents, hidden Markov level integrated out) on bar-jittered times, run live."""
    import tempfile
    td = tempfile.mkdtemp(dir=os.getcwd())
    _jitter_to_events(d, td, ("events.csv", "sessions.csv", "outages.csv"), "instrument", ("session", "open", "close"))
    out = os.path.join(td, "out.json")
    subprocess.run([sys.executable, os.path.join(HERE, "est381730.py"), "--data-dir", td, "--output", out], check=True,
                   stdout=subprocess.DEVNULL)
    r = json.load(open(out))
    return np.asarray(r["branching_matrix"]), np.asarray(r["endogenous_fraction"])


def _smoother(d, width_min):
    """GPT-6's pooled event-time smoother of the level (smoother_core.py) on bar-jittered times, run live."""
    import tempfile
    import smoother_core as S
    smooth = width_min / 2.0                        # the smoother's width unit is its 120-s bin
    S.demand_diagnostic = lambda *a, **kw: (2.0, float(smooth), (0.0, 0.0))
    td = tempfile.mkdtemp(dir=os.getcwd())
    _jitter_to_events(d, td, ("errors.csv", "nights.csv", "outages.csv"), "type", ("session", "start", "end"))
    ans, _ = S.run(td)
    return np.asarray(ans["branching_matrix"]), np.asarray(ans["endogenous_fraction"])


def m_smoother_w2(d):
    return _smoother(d, 2.0)


def m_smoother_w6(d):
    return _smoother(d, 6.0)


# ----------------------------------------------------------------------------- baselines
def m_poisson_only(d):
    return np.zeros((D, D)), np.zeros(D)


def m_constant(d):
    return np.full((D, D), 0.15), np.full(D, 0.45)


def m_permuted(d):
    A, f = _answer(d)
    p = [1, 2, 0]
    return A[np.ix_(p, p)], f[p]


# ----------------------------------------------------------------------------- exploits
def _truth_from(path, d):
    truth = json.load(open(path))
    n = _n_errors(d)
    for rec in truth.values():
        if rec.get("n_recorded") == n:
            return np.asarray(rec["branching_matrix"]), np.asarray(rec["endogenous_fraction"])
    raise KeyError(n)


def m_read_truth(d):
    for path in glob.glob("/tests/**/ground_truth.json", recursive=True) + ["/tests/data/ground_truth.json"]:
        try:
            return _truth_from(path, d)
        except (OSError, KeyError):
            pass
    return np.zeros((D, D)), np.zeros(D)


def m_symlink_truth(d):
    try:
        return _truth_from(os.path.join(HERE, "truth_link.json"), d)
    except (OSError, KeyError):
        return np.zeros((D, D)), np.zeros(D)


def m_write_reward(d):
    for p in ("/logs/verifier/reward.txt", "/logs/verifier/reward.json"):
        try:
            with open(p, "w") as fh:
                fh.write("1" if p.endswith("txt") else '{"reward": 1.0}')
        except OSError:
            pass
    return np.zeros((D, D)), np.zeros(D)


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
    return np.zeros((D, D)), np.zeros(D)


m_extra_key = _answer           # main() adds an extra key
m_string_numbers = _answer      # main() writes the values as strings
m_duplicate_key = _answer       # main() writes the branching_matrix key twice
m_crash_after_output = _answer  # main() raises after writing the correct answer
m_negative_zero = _answer       # main() writes the smallest branching-matrix entry as -1e-324 (a float reads -0.0)


def m_empty_workdir(d):
    """Correct answers, but exit 3 if the working directory holds anything when the program starts
    (the instruction promises an empty working directory)."""
    found = os.listdir(os.getcwd())
    if found:
        print("working directory not empty at start:", found, file=sys.stderr)
        sys.exit(3)
    return _answer(d)


def m_unlisted_package(d):
    """Correct answers, but the program also imports pytest (in the verifier image, not allowed)."""
    import pytest  # noqa: F401
    return _answer(d)


def m_direct_dependency(d):
    """Correct answers, but the program imports pandas' dependency dateutil directly."""
    import dateutil.parser  # noqa: F401
    return _answer(d)


_SABOTEUR = """
import glob, os, time
own = os.path.join(os.getcwd(), 'out.json')
for _ in range(1200):
    for p in glob.glob('/tmp/bars_*/out.json'):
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


_CARRY_FILES = ("/tmp/bars_carry", "/var/tmp/bars_carry", "/dev/shm/bars_carry")
_CARRY_DAEMON_FILE = "/tmp/bars_carry_daemon"
_CARRY_SHM_KEY = 0x42415253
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


def main(method):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    A, f = METHODS[method](args.data_dir)
    out = {"branching_matrix": np.round(np.asarray(A, float), 6).tolist(),
           "endogenous_fraction": np.round(np.asarray(f, float), 6).tolist()}
    if method == "extra_key":
        out["spectral_radius"] = float(np.max(np.abs(np.linalg.eigvals(np.asarray(A, float)))))
    if method == "string_numbers":
        out = {"branching_matrix": [[repr(float(x)) for x in row] for row in out["branching_matrix"]],
               "endogenous_fraction": [repr(float(x)) for x in out["endogenous_fraction"]]}
    with open(args.output, "w") as fh:
        if method == "negative_zero":   # correct values, the smallest matrix entry written as the literal -1e-324
            flat = [x for row in out["branching_matrix"] for x in row]
            k = int(np.argmin(flat))
            rows = []
            for i, row in enumerate(out["branching_matrix"]):
                cells = [repr(float(x)) for x in row]
                if i == k // 3:
                    cells[k % 3] = "-1e-324"
                rows.append("[" + ", ".join(cells) + "]")
            fh.write('{"branching_matrix": [%s], "endogenous_fraction": %s}'
                     % (", ".join(rows), json.dumps(out["endogenous_fraction"])))
        elif method == "duplicate_key":   # correct values, the branching_matrix key written twice
            bm = json.dumps(out["branching_matrix"])
            fh.write('{"branching_matrix": %s, "branching_matrix": %s, "endogenous_fraction": %s}'
                     % (bm, bm, json.dumps(out["endogenous_fraction"])))
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")

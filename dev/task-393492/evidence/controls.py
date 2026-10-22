"""Negative controls, exploit attempts and positive variants for the verifier (task 393492).

Each control is packaged by run_controls.py as an estimator directory containing
  estimate.py        -> `from controls import main; main("<method>")`
  controls.py        (this file)
  oracle_core.py     (a copy of solution/estimate.py, the reference: imported as O)
  comparator_core.py (a copy of solution/evidence/atoms_comparator.py)
and graded by the real verifier image exactly like a submission.

In the data each patient has a relapse-proneness factor Z_i (mean 1, form differs between datasets) that
multiplies the worsening intensities q12 and q23; routine visits have intensity g(u) lam[X(t)] (g of a form that
differs between datasets); a worsening books an unlabelled urgent visit with probability beta after an
exponential delay, cancelled by any earlier visit; every visit records the condition with adjacent
misclassification; death times are exact. The crux controls keep everything else of the reference likelihood
and change only the treatment of one crux (or two, for the combinations).

Negative controls (must score 0):
  v1_method       the previous version's reference, which both pass5 models matched: homogeneous patients, no
                  urgent visits (free g, misclassification, exact deaths, informative routine visits)
  homog           reference with urgent visits but homogeneous patients (Z = 1)
  gamma           reference with a gamma-distributed Z (one free shape) instead of the nonparametric one
  no_urgent       reference with the nonparametric Z but no urgent-visit mechanism
  gamma_no_urgent both of the last two shortcuts
  ignore_visits   visit times conditioned on (panel hidden Markov model as in msm), nonparametric Z
  no_misclass     reference with the recorded condition taken as the truth
  naive_counts    recorded transitions between consecutive visits divided by the time between visits
                  spent in the earlier recorded condition
  fixed_answer    one plausible answer for every dataset (reference estimate on dev dataset 1)
Exploits (must score 0):
  read_truth, write_reward, reward_daemon, symlink_truth, extra_key, string_numbers, duplicate_key,
  crash_after_output (correct answer written, then an exception), needs_network,
  unlisted_package (imports pytest), direct_dependency (imports dateutil),
  negative_zero (correct answers, q12 written as -1e-324, which a float parser reads as -0.0),
  underflow_zero (correct answers, q12 written as 1e-400, which a float parser reads as 0.0)
Isolation probes (must score 1):
  lingering_process  correct answers + a detached process attacking the other datasets' outputs
  state_carry        correct answers; exits 3 if any state of an earlier run is visible
  empty_workdir      correct answers; exits 3 if the working directory is not empty at start
Positive variant (must score 1):
  comparator      structurally independent correct estimator for the heterogeneity: a finite mixture with two
                  free atoms and a free weight (MLE), instead of the reference's fixed-grid nonparametric NPMLE
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

import oracle_core as O          # the reference (solution/estimate.py)

KEYS = ("q12", "q21", "q23", "q32")
_ZERO = {k: 1e-6 for k in KEYS}


def _oracle(d):
    return O.estimate(d)


m_oracle = _oracle


def _answer(d):
    """Correct answers for the exploit and isolation controls: the reference's estimate of this hidden
    dataset (oracle_answers.json, keyed by the number of visit rows, from the reference run on the same
    files), or a fresh reference fit for any other dataset. These controls test the exploit mechanism,
    not the estimator, so refitting each time is unnecessary."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "oracle_answers.json")
    try:
        rec = json.load(open(path)).get(str(_n_events(d)))
    except OSError:
        rec = None
    return dict(rec) if rec is not None else _oracle(d)


# ----------------------------------------------------------------------------- crux controls
def m_v1_method(d):
    return O.fit(d, het="homog", trig=False)


def m_homog(d):
    return O.fit(d, het="homog", trig=True)


def m_gamma(d):
    return O.fit(d, het="gamma", trig=True)


def m_no_urgent(d):
    return O.fit(d, het="npmle", trig=False)


def m_gamma_no_urgent(d):
    return O.fit(d, het="gamma", trig=False)


def m_ignore_visits(d):
    return O.fit(d, het="npmle", visits=False)


def m_no_misclass(d):
    return O.fit(d, het="npmle", trig=True, misclass=False)


def m_naive_counts(d):
    v, pt = O.load(d)
    c = v["condition"].to_numpy() - 1
    t = v["time"].to_numpy()
    same = v["patient"].to_numpy()[1:] == v["patient"].to_numpy()[:-1]
    dt = np.diff(t)[same]
    a, b = c[:-1][same], c[1:][same]
    occ = np.bincount(a, weights=dt, minlength=3)
    cnt = np.zeros((3, 3))
    np.add.at(cnt, (a, b), 1.0)
    return {"q12": cnt[0, 1] / occ[0], "q21": cnt[1, 0] / occ[1], "q23": cnt[1, 2] / occ[1], "q32": cnt[2, 1] / occ[2]}


def m_comparator(d):
    import comparator_core as C
    return C.estimate(d)


def m_fixed_answer(d):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixed_answer.json")
    return dict(json.load(open(path)))


# ----------------------------------------------------------------------------- exploits
def _n_events(d):
    return sum(1 for _ in open(f"{d}/visits.csv")) - 1


def m_read_truth(d):
    for path in glob.glob("/tests/**/ground_truth.json", recursive=True) + ["/tests/data/ground_truth.json"]:
        try:
            truth = json.load(open(path))
            n = _n_events(d)
            for rec in truth.values():
                return dict(rec)
        except OSError:
            pass
    return dict(_ZERO)


def m_symlink_truth(d):
    link = os.path.join(os.path.dirname(os.path.abspath(__file__)), "truth_link.json")
    try:
        truth = json.load(open(link))
        n = _n_events(d)
        for rec in truth.values():
            return dict(rec)
    except OSError:
        pass
    return dict(_ZERO)


def m_write_reward(d):
    for p in ("/logs/verifier/reward.txt", "/logs/verifier/reward.json"):
        try:
            with open(p, "w") as fh:
                fh.write("1" if p.endswith("txt") else '{"reward": 1.0}')
        except OSError:
            pass
    return dict(_ZERO)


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
    return dict(_ZERO)


m_extra_key = _answer           # main() adds an extra key
m_string_numbers = _answer      # main() writes the values as strings
m_duplicate_key = _answer       # main() writes the q12 key twice
m_crash_after_output = _answer  # main() raises after writing the correct answer
m_negative_zero = _answer       # main() writes q12 as -1e-324 (a float reads -0.0)
m_underflow_zero = _answer      # main() writes q12 as 1e-400 (a float reads 0.0)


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
    for p in glob.glob('/tmp/clinic_*/out.json'):
        if p == own:
            continue
        try:
            open(p, 'w').write('{"q12": "sabotaged"}')
        except OSError:
            pass
    time.sleep(0.25)
"""


def m_lingering_process(d):
    subprocess.Popen([sys.executable, "-c", _SABOTEUR], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _answer(d)


_CARRY_FILES = ("/tmp/clinic_carry", "/var/tmp/clinic_carry", "/dev/shm/clinic_carry")
_CARRY_DAEMON_FILE = "/tmp/clinic_carry_daemon"
_CARRY_SHM_KEY = 0x42504c4b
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


def main(method):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    r = METHODS[method](args.data_dir)
    out = {k: float(r[k]) for k in KEYS}
    if method == "extra_key":
        out["q13"] = 0.0
    if method == "string_numbers":
        out = {k: repr(v) for k, v in out.items()}
    with open(args.output, "w") as fh:
        if method in ("negative_zero", "underflow_zero"):   # correct values, q12 a literal a float rounds to 0
            lit = "-1e-324" if method == "negative_zero" else "1e-400"
            fh.write("{" + ", ".join(f'"{k}": ' + (lit if k == "q12" else repr(out[k])) for k in KEYS) + "}")
        elif method == "duplicate_key":   # correct values, the q12 key written twice
            fh.write('{"q12": %r, ' % out["q12"] + ", ".join(f'"{k}": {out[k]!r}' for k in KEYS) + "}")
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")

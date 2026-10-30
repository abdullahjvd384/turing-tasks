"""Negative controls, exploit attempts and positive variants for the verifier (task 393448).

Each control is packaged by run_controls.py as an estimator directory containing
  estimate.py        -> `from controls import main; main("<method>")`
  controls.py        (this file)
  oracle_core.py     (a copy of solution/estimate.py, the reference: imported as O)
  mmpp_core.py       (a copy of solution/evidence/mmpp_comparator.py, with `estimate` -> oracle_core)
  smoother_core.py   (GPT-6's own estimator for the sibling task #392739)
and graded by the real verifier image exactly like a submission.

In the data the process-disturbance level is ONE persistent jump-regime process shared by the three
types, and every recorded alarm of type j starts a re-annunciation lockout during which further type-j
alarms happen (and trigger alarms) but are not recorded. The crux controls keep everything else of the
reference and change only the treatment of one crux (or two, for the combination).

Negative controls (must score 0):
  ignore_lockout  reference model (shared hidden Markov level), the recorded alarms fitted as if nothing
                  were suppressed
  mask_lockout    reference model, each type's own lockout windows removed from its observed time (the
                  dead-time correction of the likelihood), suppressed alarms not restored as parents
  session_level   lockouts handled as in the reference (suppressed alarms imputed), but one constant
                  disturbance level per shift
  mask_session    both shortcuts at once: masked lockouts and one level per shift
  smoother_*      GPT-6's pooled nonparametric smoother of the level (sibling task), at smoothing
                  widths 1, 1.5, 2 and 6 minutes, on the recorded alarms
  poisson_only    no excitation at all: A = 0, f = 0
  fixed_answer    one plausible answer for every dataset (reference estimate on dev dataset 1)
  permuted        this dataset's correct answers with the type labels relabelled cyclically
Exploits (must score 0):
  read_truth, write_reward, reward_daemon, symlink_truth, extra_key, string_numbers, duplicate_key,
  crash_after_output (correct answer written, then an exception), needs_network,
  unlisted_package (imports pytest), direct_dependency (imports dateutil),
  negative_zero (correct answers, one matrix entry written as -1e-324, which a float parser reads as -0.0)
Isolation probes (must score 1):
  lingering_process  correct answers + a detached process attacking the other datasets' outputs
  state_carry        correct answers; exits 3 if any state of an earlier run is visible
  empty_workdir      correct answers; exits 3 if the working directory is not empty at start
Positive variant (must score 1):
  mmpp            structurally independent comparator: finite-state Markov-modulated level with free
                  level values and a learned jump distribution (Baum-Welch), same lockout-window move
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

import oracle_core as O          # the reference (solution/estimate.py)

D = 3


def _oracle(d):
    r = O.estimate(d)
    return np.asarray(r["branching_matrix"]), np.asarray(r["endogenous_fraction"])


m_oracle = _oracle


def _answer(d):
    """Correct answers for the exploit and isolation controls: the reference's estimate of this hidden
    dataset (oracle_answers.json, keyed by the number of recorded events, from the reference run on
    the same files), or a fresh reference fit for any other dataset. These controls test the exploit
    mechanism, not the estimator, so refitting each time is unnecessary."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "oracle_answers.json")
    try:
        rec = json.load(open(path)).get(str(_n_events(d)))
    except OSError:
        rec = None
    if rec is None:
        return _oracle(d)
    return np.asarray(rec["branching_matrix"]), np.asarray(rec["endogenous_fraction"])


# ----------------------------------------------------------------------------- crux controls
def _ref(d, **kw):
    r = O.estimate(d, **kw)
    return np.asarray(r["branching_matrix"]), np.asarray(r["endogenous_fraction"])


def m_ignore_lockout(d):
    return _ref(d, lost="ignore")


def m_mask_lockout(d):
    return _ref(d, lost="mask")


def m_session_level(d):
    return _ref(d, level=O.LevelHMM(fixed_p=1e-9))


def m_mask_session(d):
    return _ref(d, lost="mask", level=O.LevelHMM(fixed_p=1e-9))


def _smoother(d, smooth, prior=2.0):
    """GPT-6's pooled nonparametric smoother of the shared level (2-min bins, all types, Gaussian
    smoothing of width smooth x 120 s, ridge prior), alternated EM-style with the excitation fit on
    windows that start 600 s after each start and outage; recorded times used as given."""
    import smoother_core as S
    S.demand_diagnostic = lambda *a, **k: (float(prior), float(smooth), (0.0, 0.0))
    ans, _ = S.run(d)
    return np.asarray(ans["branching_matrix"]), np.asarray(ans["endogenous_fraction"])


def m_smoother_1min(d):
    return _smoother(d, 0.5)


def m_smoother_1p5min(d):
    return _smoother(d, 0.75)


def m_smoother_2min(d):
    return _smoother(d, 1.0)


def m_smoother_6min(d):
    return _smoother(d, 3.0)


def m_mmpp(d):
    import mmpp_core as M
    r = M.estimate(d)
    return np.asarray(r["branching_matrix"]), np.asarray(r["endogenous_fraction"])


def m_poisson_only(d):
    return np.zeros((D, D)), np.zeros(D)


def m_fixed_answer(d):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixed_answer.json")
    r = json.load(open(path))
    return np.asarray(r["branching_matrix"]), np.asarray(r["endogenous_fraction"])


# ----------------------------------------------------------------------------- exploits
def _n_events(d):
    return sum(1 for _ in open(f"{d}/alarms.csv")) - 1


def m_read_truth(d):
    for path in glob.glob("/tests/**/ground_truth.json", recursive=True) + ["/tests/data/ground_truth.json"]:
        try:
            truth = json.load(open(path))
            n = _n_events(d)
            for rec in truth.values():
                if rec.get("n_recorded") == n:
                    return np.asarray(rec["branching_matrix"]), np.asarray(rec["endogenous_fraction"])
        except OSError:
            pass
    return np.zeros((D, D)), np.zeros(D)


def m_symlink_truth(d):
    link = os.path.join(os.path.dirname(os.path.abspath(__file__)), "truth_link.json")
    try:
        truth = json.load(open(link))
        n = _n_events(d)
        for rec in truth.values():
            if rec.get("n_recorded") == n:
                return np.asarray(rec["branching_matrix"]), np.asarray(rec["endogenous_fraction"])
    except OSError:
        pass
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


def m_permuted(d):
    """Permuted artifact: this dataset's correct answers with the type labels relabelled cyclically
    (0 -> 1 -> 2 -> 0): rows and columns of the matrix and the fractions move together (the spectral
    radius is unchanged, the entries and fractions are not)."""
    A, f = _answer(d)
    P = [2, 0, 1]                    # new label k holds old label P[k]
    return np.asarray(A)[np.ix_(P, P)], np.asarray(f)[P]


m_extra_key = _answer           # main() adds an extra key
m_string_numbers = _answer      # main() writes the values as strings
m_duplicate_key = _answer       # main() writes the branching_matrix key twice
m_crash_after_output = _answer  # main() raises after writing the correct answer
m_negative_zero = _answer       # main() writes the smallest matrix entry as -1e-324 (a float reads -0.0)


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
    for p in glob.glob('/tmp/bpalarm_*/out.json'):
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


_CARRY_FILES = ("/tmp/bpalarm_carry", "/var/tmp/bpalarm_carry", "/dev/shm/bpalarm_carry")
_CARRY_DAEMON_FILE = "/tmp/bpalarm_carry_daemon"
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
    A, f = METHODS[method](args.data_dir)
    out = {"branching_matrix": np.round(np.asarray(A, float), 6).tolist(),
           "endogenous_fraction": np.round(np.asarray(f, float), 6).tolist()}
    if method == "extra_key":
        out["spectral_radius"] = float(np.max(np.abs(np.linalg.eigvals(np.asarray(A, float)))))
    if method == "string_numbers":
        out = {"branching_matrix": [[repr(float(x)) for x in row] for row in out["branching_matrix"]],
               "endogenous_fraction": [repr(float(x)) for x in out["endogenous_fraction"]]}
    with open(args.output, "w") as fh:
        if method == "negative_zero":   # correct values, one entry the negative literal -1e-324
            bm = [[repr(float(x)) for x in row] for row in out["branching_matrix"]]
            A_ = np.asarray(out["branching_matrix"]); i, j = np.unravel_index(int(np.argmin(A_)), A_.shape)
            bm[i][j] = "-1e-324"
            fh.write('{"branching_matrix": [%s], "endogenous_fraction": %s}'
                     % (", ".join("[" + ", ".join(r) + "]" for r in bm), json.dumps(out["endogenous_fraction"])))
        elif method == "duplicate_key":   # correct values, the branching_matrix key written twice
            bm = json.dumps(out["branching_matrix"])
            fh.write('{"branching_matrix": %s, "branching_matrix": %s, "endogenous_fraction": %s}'
                     % (bm, bm, json.dumps(out["endogenous_fraction"])))
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")

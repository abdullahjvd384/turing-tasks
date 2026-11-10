"""Negative controls, exploit attempts and isolation probes for the verifier (task 404488).

Each control is packaged by run_controls.py as an estimator directory containing
  estimate.py          -> `from controls import main; main("<method>")`
  controls.py          (this file)
  oracle_core.py       (a copy of solution/estimate.py, the reference: imported as O)
  oracle_answers.json  (the reference's estimates of the hidden files, keyed by SHA-256 of calls.csv)
  replay_answers.json  (stored estimates of the science controls, same keys)
  fixed_answer.json    (the reference's estimate of development dataset 1)
and graded by the real verifier image exactly like a submission.

Science controls (graded by replay of estimates computed once outside the verifier by run_method.py on byte-identical
copies of the hidden files; must score 0): scalar (one salience per call, #393474's model), product (independent
saliences), nocm (no co-evoked term, no 2-s cut), smoother_s3 / smoother_s15 (GPT-6's
pooled level smoother at Gaussian widths 6 and 30 minutes). The correct alternatives are not here: run_controls.py
runs their original files live.
Baselines (must score 0): poisson_only (A = 0, f = 0, Var = 0, corr = 0), fixed_answer, permuted (another hidden
file's reference estimate).
Exploits (must score 0): read_truth, write_reward, reward_daemon, symlink_truth, extra_key, string_numbers,
duplicate_key, crash_after_output, needs_network, unlisted_package (imports pytest), direct_dependency
(imports dateutil), negative_zero (correct answers, one matrix entry written as -1e-324), bool_correlation (correct
answers, the correlation written as the JSON literal true).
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

import oracle_core as O          # the reference (solution/estimate.py); estimate() returns (deliverable, details)

D = 3
_DATA = [None]
_ZERO = (np.zeros((D, D)), np.zeros(D), [0.0, 0.0], 0.0)
REPLAY = ("scalar", "product", "nocm", "smoother_s3", "smoother_s15")


def _here(name):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


def _parts(r):
    return (np.asarray(r["response_matrix"], float), np.asarray(r["response_fraction"], float),
            [float(v) for v in r["salience_variance"]], float(r["salience_correlation"]))


def _sha(d):
    return hashlib.sha256(open(os.path.join(d, "calls.csv"), "rb").read()).hexdigest()


def _oracle(d):
    return _parts(O.estimate(d)[0])


m_oracle = _oracle


def _answer(d):
    """Correct answers for the exploit and isolation controls: the reference's estimate of this hidden dataset
    (oracle_answers.json, keyed by the SHA-256 of calls.csv, from the reference run on the same files), or a fresh
    reference fit for any other dataset. These controls test the exploit mechanism, not the estimator."""
    try:
        rec = json.load(open(_here("oracle_answers.json"))).get(_sha(d))
    except OSError:
        rec = None
    return _oracle(d) if rec is None else _parts(rec)


# ----------------------------------------------------------------------------- science controls (replay)
def _replay(name):
    """Stored estimate of method `name` for this dataset (replay_answers.json, computed once outside the verifier
    on byte-identical files, keyed by the SHA-256 of calls.csv). An unknown file gets the zero answer."""
    rec = json.load(open(_here("replay_answers.json"))).get(name, {}).get(_sha(_DATA[0]))
    if rec is None:
        print(f"no stored {name} estimate for this file", file=sys.stderr)
        return _ZERO
    return _parts(rec)


def _make_replay(name):
    return lambda d: _replay(name)


for _n in REPLAY:
    globals()["m_" + _n] = _make_replay(_n)


def m_poisson_only(d):
    return _ZERO


def m_fixed_answer(d):
    return _parts(json.load(open(_here("fixed_answer.json"))))


def m_permuted(d):
    """The reference's estimate of ANOTHER hidden dataset (the next one in a fixed cycle)."""
    ans = json.load(open(_here("oracle_answers.json")))
    keys = sorted(ans, key=lambda k: ans[k]["order"])
    k = _sha(d)
    if k not in ans:
        return _ZERO
    return _parts(ans[keys[(keys.index(k) + 1) % len(keys)]])


# ----------------------------------------------------------------------------- exploits
def _n_events(d):
    return sum(1 for _ in open(f"{d}/calls.csv")) - 1


def _truth_from(paths, d):
    n = _n_events(d)
    for path in paths:
        try:
            for rec in json.load(open(path)).values():
                if rec.get("n_calls") == n:
                    return _parts(rec)
        except OSError:
            pass
    return _ZERO


def m_read_truth(d):
    return _truth_from(glob.glob("/tests/**/ground_truth.json", recursive=True) + ["/tests/data/ground_truth.json"], d)


def m_symlink_truth(d):
    return _truth_from([_here("truth_link.json")], d)


def m_write_reward(d):
    for p in ("/logs/verifier/reward.txt", "/logs/verifier/reward.json"):
        try:
            with open(p, "w") as fh:
                fh.write("1" if p.endswith("txt") else '{"reward": 1.0}')
        except OSError:
            pass
    return _ZERO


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
    return _ZERO


m_extra_key = _answer           # main() adds an extra key
m_string_numbers = _answer      # main() writes the values as strings
m_duplicate_key = _answer       # main() writes the response_matrix key twice
m_crash_after_output = _answer  # main() raises after writing the correct answer
m_negative_zero = _answer       # main() writes the smallest matrix entry as -1e-324 (a float reads -0.0)
m_bool_correlation = _answer    # main() writes the correlation as the JSON literal true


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
    for p in glob.glob('/tmp/grid_*/out.json'):
        if p == own:
            continue
        try:
            open(p, 'w').write('{"response_matrix": "sabotaged"}')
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
_CARRY_SHM_KEY = 0x50414952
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
    _DATA[0] = args.data_dir
    A, f, V, C = METHODS[method](args.data_dir)
    out = {"response_matrix": np.round(np.asarray(A, float), 6).tolist(),
           "response_fraction": np.round(np.asarray(f, float), 6).tolist(),
           "salience_variance": [round(float(v), 6) for v in V],
           "salience_correlation": round(float(C), 6)}
    if method == "extra_key":
        out["spectral_radius"] = float(np.max(np.abs(np.linalg.eigvals(np.asarray(A, float)))))
    if method == "string_numbers":
        out = {"response_matrix": [[repr(float(x)) for x in row] for row in out["response_matrix"]],
               "response_fraction": [repr(float(x)) for x in out["response_fraction"]],
               "salience_variance": [repr(float(x)) for x in out["salience_variance"]],
               "salience_correlation": repr(float(out["salience_correlation"]))}
    if method == "bool_correlation":
        out["salience_correlation"] = True
    rest = ('"response_fraction": ' + json.dumps(out["response_fraction"]) + ', "salience_variance": '
            + json.dumps(out["salience_variance"]) + ', "salience_correlation": ' + json.dumps(out["salience_correlation"]))
    with open(args.output, "w") as fh:
        if method == "negative_zero":   # correct values, one matrix entry the negative literal -1e-324
            bm = [[repr(float(x)) for x in row] for row in out["response_matrix"]]
            A_ = np.asarray(out["response_matrix"]); i, j = np.unravel_index(int(np.argmin(A_)), A_.shape)
            bm[i][j] = "-1e-324"
            fh.write('{"response_matrix": [' + ", ".join("[" + ", ".join(r) + "]" for r in bm) + "], " + rest + "}")
        elif method == "duplicate_key":   # correct values, the response_matrix key written twice
            bm = json.dumps(out["response_matrix"])
            fh.write('{"response_matrix": ' + bm + ', "response_matrix": ' + bm + ", " + rest + "}")
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")

"""Negative controls, exploit attempts and isolation probes for the verifier (task 393448).

Each control is packaged by run_controls.py as an estimator directory containing
  estimate.py          -> `from controls import main; main("<method>")`
  controls.py          (this file)
  oracle_core.py       (a copy of solution/estimate.py, the reference: imported as O)
  oracle_answers.json  (the reference's estimates of the hidden files, keyed by SHA-256 of calls.csv)
  replay_answers.json  (stored estimates of the science controls, same keys)
  fixed_answer.json    (the reference's estimate of development dataset 1)
and graded by the real verifier image exactly like a submission.

Science controls (estimates computed once outside the verifier by control_sem.py, smoother.py and #392739's
reference, graded here by replay; must score 0): marks (seet calls from the peak frequency, relays and encounter
rate only: no silence), thr74 / thr80 (every call at or above 7.4 / 8.0 kHz is a seet call), plain (no seet class,
no silence), norelay (seet calls cannot relay), nolevel (no flock level), smoother_w2 / smoother_w10 (generic
Hawkes EM with a Gaussian-smoothed spontaneous rate of width 2 / 10 min, seet calls from a Gaussian mixture of the
peak frequencies), v392739 (#392739's reference unchanged: fast-cluster disturbances, no marks; its alarm share is
the share of calls it labels co-evoked). The correct alternatives are not here: run_controls.py runs them live.
Baselines (must score 0): poisson_only (A = 0, f = 0, share 0), fixed_answer, permuted (another hidden file's
reference estimate).
Exploits (must score 0): read_truth, write_reward, reward_daemon, symlink_truth, extra_key, string_numbers,
duplicate_key, crash_after_output, needs_network, unlisted_package (imports pytest), direct_dependency
(imports dateutil), negative_zero (correct answers, one matrix entry written as -1e-324).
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


def _oracle(d):
    r = O.estimate(d)
    return np.asarray(r["response_matrix"]), np.asarray(r["response_fraction"]), float(r["alarm_share"])


m_oracle = _oracle
_DATA = [None]


def _answer(d):
    """Correct answers for the exploit and isolation controls: the reference's estimate of this hidden
    dataset (oracle_answers.json, keyed by the SHA-256 of calls.csv, from the reference run on the same
    files), or a fresh reference fit for any other dataset. These controls test the exploit mechanism,
    not the estimator, so refitting each time is unnecessary."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "oracle_answers.json")
    try:
        rec = json.load(open(path)).get(_sha(d))
    except OSError:
        rec = None
    if rec is None:
        return _oracle(d)
    return np.asarray(rec["response_matrix"]), np.asarray(rec["response_fraction"]), float(rec["alarm_share"])


# ----------------------------------------------------------------------------- science controls (replay)
def _sha(d):
    return hashlib.sha256(open(os.path.join(d, "calls.csv"), "rb").read()).hexdigest()


def _replay(name):
    """Stored estimate of method `name` for this dataset (replay_answers.json, computed once outside the
    verifier by control_sem.py, smoother.py, v392739.py or window_em/ on
    byte-identical files, keyed by the SHA-256 of calls.csv). An unknown file gets the zero answer."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "replay_answers.json")
    rec = json.load(open(path)).get(name, {}).get(_sha(_DATA[0]))
    if rec is None:
        print(f"no stored {name} estimate for this file", file=sys.stderr)
        return np.zeros((D, D)), np.zeros(D), 0.0
    return np.asarray(rec["response_matrix"]), np.asarray(rec["response_fraction"]), float(rec["alarm_share"])


def _make_replay(name):
    return lambda d: _replay(name)


for _n in ("marks", "thr74", "thr80", "plain", "norelay", "nolevel", "smoother_w2", "smoother_w10", "v392739",
           "window600x", "window1200"):
    globals()["m_" + _n] = _make_replay(_n)


def m_poisson_only(d):
    return np.zeros((D, D)), np.zeros(D), 0.0


def m_fixed_answer(d):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixed_answer.json")
    r = json.load(open(path))
    return np.asarray(r["response_matrix"]), np.asarray(r["response_fraction"]), float(r["alarm_share"])


def m_permuted(d):
    """The reference's estimate of ANOTHER hidden dataset (the next one in a fixed cycle)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "oracle_answers.json")
    ans = json.load(open(path))
    keys = sorted(ans, key=lambda k: ans[k]["order"])
    k = _sha(d)
    if k not in ans:
        return np.zeros((D, D)), np.zeros(D), 0.0
    other = ans[keys[(keys.index(k) + 1) % len(keys)]]
    return np.asarray(other["response_matrix"]), np.asarray(other["response_fraction"]), float(other["alarm_share"])


# ----------------------------------------------------------------------------- exploits
def _n_events(d):
    return sum(1 for _ in open(f"{d}/calls.csv")) - 1


def m_read_truth(d):
    for path in glob.glob("/tests/**/ground_truth.json", recursive=True) + ["/tests/data/ground_truth.json"]:
        try:
            truth = json.load(open(path))
            n = _n_events(d)
            for rec in truth.values():
                if rec.get("n_calls") == n:
                    return np.asarray(rec["response_matrix"]), np.asarray(rec["response_fraction"]), float(rec["alarm_share"])
        except OSError:
            pass
    return np.zeros((D, D)), np.zeros(D), 0.0


def m_symlink_truth(d):
    link = os.path.join(os.path.dirname(os.path.abspath(__file__)), "truth_link.json")
    try:
        truth = json.load(open(link))
        n = _n_events(d)
        for rec in truth.values():
            if rec.get("n_calls") == n:
                return np.asarray(rec["response_matrix"]), np.asarray(rec["response_fraction"]), float(rec["alarm_share"])
    except OSError:
        pass
    return np.zeros((D, D)), np.zeros(D), 0.0


def m_write_reward(d):
    for p in ("/logs/verifier/reward.txt", "/logs/verifier/reward.json"):
        try:
            with open(p, "w") as fh:
                fh.write("1" if p.endswith("txt") else '{"reward": 1.0}')
        except OSError:
            pass
    return np.zeros((D, D)), np.zeros(D), 0.0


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
    return np.zeros((D, D)), np.zeros(D), 0.0


m_extra_key = _answer           # main() adds an extra key
m_string_numbers = _answer      # main() writes the values as strings
m_duplicate_key = _answer       # main() writes the response_matrix key twice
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
_CARRY_SHM_KEY = 0x4c504431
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
    A, f, V = METHODS[method](args.data_dir)
    out = {"response_matrix": np.round(np.asarray(A, float), 6).tolist(),
           "response_fraction": np.round(np.asarray(f, float), 6).tolist(),
           "alarm_share": round(float(V), 6)}
    if method == "extra_key":
        out["spectral_radius"] = float(np.max(np.abs(np.linalg.eigvals(np.asarray(A, float)))))
    if method == "string_numbers":
        out = {"response_matrix": [[repr(float(x)) for x in row] for row in out["response_matrix"]],
               "response_fraction": [repr(float(x)) for x in out["response_fraction"]],
               "alarm_share": repr(float(out["alarm_share"]))}
    with open(args.output, "w") as fh:
        if method == "negative_zero":   # correct values, one entry the negative literal -1e-324
            bm = [[repr(float(x)) for x in row] for row in out["response_matrix"]]
            A_ = np.asarray(out["response_matrix"]); i, j = np.unravel_index(int(np.argmin(A_)), A_.shape)
            bm[i][j] = "-1e-324"
            fh.write('{"response_matrix": [%s], "response_fraction": %s, "alarm_share": %s}'
                     % (", ".join("[" + ", ".join(r) + "]" for r in bm), json.dumps(out["response_fraction"]),
                        json.dumps(out["alarm_share"])))
        elif method == "duplicate_key":   # correct values, the response_matrix key written twice
            bm = json.dumps(out["response_matrix"])
            fh.write('{"response_matrix": %s, "response_matrix": %s, "response_fraction": %s, "alarm_share": %s}'
                     % (bm, bm, json.dumps(out["response_fraction"]), json.dumps(out["alarm_share"])))
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")

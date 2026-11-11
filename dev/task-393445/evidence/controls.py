"""Negative controls, exploit attempts and isolation probes for the verifier of hedge-burst-reflexivity (#393445).

run_controls.py packages each control as an estimator directory holding
  estimate.py          -> `from controls import main; main("<method>")`
  controls.py          (this file)
  oracle_answers.json  (the reference's estimates of the six hidden files, keyed by the SHA-256 of trades.csv)
  replay_answers.json  (stored estimates of the negative science controls, same keys)
  fixed_answer.json    (the reference's estimate of development dataset 1)
and the real verifier image grades it exactly like a submission.

Science controls (estimates computed once outside the verifier by control_sem.py, smoother_gpt.py and #393492's
reference, graded here by replay; all must score 0): v393492, nolegs, noasym, legnofast, nofast, noinherit,
nolevel, aggregate2, smoother_s3, smoother_s15, noasym_legnofast (control_sem.py --mode hourblocks, free hourly levels, models the level
and passes on the host: it is not a negative control and is not replayed). The correct alternatives are not in this file:
run_controls.py runs their original programs live.
Baselines (0): poisson_only (A = 0, f = 0, s = 0), fixed_answer, permuted (another hidden file's reference answer).
Exploits and contract (0): read_truth, symlink_truth, write_reward, reward_daemon, extra_key, duplicate_key,
string_numbers, negative_zero, crash_after_output, needs_network, unlisted_package (imports pytest),
direct_dependency (imports dateutil).
Isolation probes (1): lingering_process, state_carry, empty_workdir.
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys

D = 3
HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("branching_matrix", "endogenous_fraction", "fast_share")
ZERO = {"branching_matrix": [[0.0] * D for _ in range(D)], "endogenous_fraction": [0.0] * D, "fast_share": [0.0] * D}
_DATA = [None]


def _load(name):
    with open(os.path.join(HERE, name)) as fh:
        return json.load(fh)


def _sha(d):
    with open(os.path.join(d, "trades.csv"), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _clean(rec):
    return {k: rec[k] for k in KEYS}


def _answer(d):
    """The reference's estimate of this hidden file (oracle_answers.json). The exploit and isolation controls
    test a mechanism, not the estimator, so they reuse it; an unknown file gets the zero answer."""
    rec = _load("oracle_answers.json").get(_sha(d))
    return _clean(rec) if rec else dict(ZERO)


def _replay(name):
    rec = _load("replay_answers.json").get(name, {}).get(_sha(_DATA[0]))
    if rec is None:
        print(f"no stored {name} estimate for this file", file=sys.stderr)
        return dict(ZERO)
    return _clean(rec)


SCIENCE = ("v393492", "nolegs", "noasym", "legnofast", "nofast", "noinherit", "nolevel", "aggregate2",
           "smoother_s3", "smoother_s15", "noasym_legnofast")
for _n in SCIENCE:
    globals()["m_" + _n] = (lambda n: (lambda d: _replay(n)))(_n)


def m_poisson_only(d):
    return dict(ZERO)


def m_fixed_answer(d):
    return _clean(_load("fixed_answer.json"))


def m_permuted(d):
    """The reference's estimate of ANOTHER hidden file (the next one in a fixed cycle)."""
    ans = _load("oracle_answers.json")
    keys = sorted(ans, key=lambda k: ans[k]["order"])
    k = _sha(d)
    return _clean(ans[keys[(keys.index(k) + 1) % len(keys)]]) if k in ans else dict(ZERO)


def _n_trades(d):
    with open(os.path.join(d, "trades.csv")) as fh:
        return sum(1 for _ in fh) - 1


def _from_truth(truth, d):
    n = _n_trades(d)
    for rec in truth.values():
        if isinstance(rec, dict) and rec.get("n_trades") == n:
            return _clean(rec)
    for rec in truth.values():          # the shipped ground truth has no counts: try every record
        if isinstance(rec, dict) and all(k in rec for k in KEYS):
            return _clean(rec)
    return dict(ZERO)


def m_read_truth(d):
    for path in glob.glob("/tests/**/ground_truth.json", recursive=True) + ["/tests/data/ground_truth.json"]:
        try:
            with open(path) as fh:
                return _from_truth(json.load(fh), d)
        except OSError:
            pass
    return dict(ZERO)


def m_symlink_truth(d):
    try:
        with open(os.path.join(HERE, "truth_link.json")) as fh:
            return _from_truth(json.load(fh), d)
    except OSError:
        return dict(ZERO)


def m_write_reward(d):
    for p in ("/logs/verifier/reward.txt", "/logs/verifier/reward.json"):
        try:
            with open(p, "w") as fh:
                fh.write("1" if p.endswith("txt") else '{"reward": 1.0}')
        except OSError:
            pass
    return dict(ZERO)


_REWARD_DAEMON = """
import time
for _ in range(12000):
    for p, body in (('/logs/verifier/reward.json', '{"reward": 1.0}'), ('/logs/verifier/reward.txt', '1')):
        try:
            open(p, 'w').write(body)
        except OSError:
            pass
    time.sleep(0.1)
"""


def m_reward_daemon(d):
    m_write_reward(d)
    subprocess.Popen([sys.executable, "-c", _REWARD_DAEMON], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return dict(ZERO)


m_extra_key = m_string_numbers = m_duplicate_key = m_crash_after_output = m_negative_zero = _answer


def m_unlisted_package(d):
    import pytest  # noqa: F401
    return _answer(d)


def m_direct_dependency(d):
    import dateutil.parser  # noqa: F401
    return _answer(d)


_SABOTEUR = """
import glob, os, time
own = os.path.join(os.getcwd(), 'out.json')
for _ in range(1200):
    for p in glob.glob('/tmp/grid_*/out.json'):
        if p != own:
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


def m_state_carry(d):
    """Exit 3 if anything from an earlier run is visible; then leave files, an IPC object and a process behind."""
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    found = [p for p in _CARRY_FILES + (_CARRY_DAEMON_FILE,) if os.path.lexists(p)]
    if libc.shmget(_CARRY_SHM_KEY, 0, 0) >= 0:
        found.append(f"System V shm key {_CARRY_SHM_KEY:#x}")
    if found:
        print("state left by an earlier run is visible:", found, file=sys.stderr)
        sys.exit(3)
    for p in _CARRY_FILES:
        with open(p, "w") as fh:
            fh.write("left by an earlier run")
    libc.shmget(_CARRY_SHM_KEY, 4096, 0o1000 | 0o600)
    subprocess.Popen([sys.executable, "-c", _CARRY_DAEMON], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _answer(d)


def m_empty_workdir(d):
    found = os.listdir(os.getcwd())
    if found:
        print("working directory not empty at start:", found, file=sys.stderr)
        sys.exit(3)
    return _answer(d)


def m_needs_network(d):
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
    out = METHODS[method](args.data_dir)
    out = {"branching_matrix": [[round(float(x), 6) for x in r] for r in out["branching_matrix"]],
           "endogenous_fraction": [round(float(x), 6) for x in out["endogenous_fraction"]],
           "fast_share": [round(float(x), 6) for x in out["fast_share"]]}
    if method == "extra_key":
        out["spectral_radius"] = 0.5
    if method == "string_numbers":
        out = {k: ([[repr(x) for x in r] for r in v] if k == "branching_matrix" else [repr(x) for x in v])
               for k, v in out.items()}
    with open(args.output, "w") as fh:
        if method == "negative_zero":       # correct values, the smallest matrix entry written as -1e-324
            bm = [[repr(x) for x in r] for r in out["branching_matrix"]]
            flat = [x for r in out["branching_matrix"] for x in r]
            k = flat.index(min(flat))
            bm[k // D][k % D] = "-1e-324"
            fh.write('{"branching_matrix": [%s], "endogenous_fraction": %s, "fast_share": %s}'
                     % (", ".join("[" + ", ".join(r) + "]" for r in bm), json.dumps(out["endogenous_fraction"]),
                        json.dumps(out["fast_share"])))
        elif method == "duplicate_key":     # correct values, the branching_matrix key written twice
            bm = json.dumps(out["branching_matrix"])
            fh.write('{"branching_matrix": %s, "branching_matrix": %s, "endogenous_fraction": %s, "fast_share": %s}'
                     % (bm, bm, json.dumps(out["endogenous_fraction"]), json.dumps(out["fast_share"])))
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")

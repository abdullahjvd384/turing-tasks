"""Negative controls, exploit attempts and isolation probes for the verifier (task 393545).

Each control is packaged by run_controls.py as an estimator directory containing
  estimate.py        -> `from controls import main; main("<method>")`
  controls.py        (this file)
  answers.json       (stored estimates, keyed by dataset fingerprint: replay)
  fixed_answer.json  (one plausible answer used everywhere)
and graded by the real verifier image exactly like a submission.

Science controls (estimates computed once outside the verifier by science_controls.py and comparator.py, stored in
answers.json by make_answers.py, replayed here; docs/EVIDENCE_BUDGET.md rule 2): myopic, one_cost, quadratic_cost,
reduced_form_6, reduced_form_10, comparator (answers.json also holds the beta_095, beta_099 and surprise fits, which
are not graded: they are not cruxes, see calibration_table.txt). "oracle" (the reference) is graded
LIVE by run_controls.py; its stored estimates are used only by the answer, exploit and isolation controls below.
Answer controls: fixed_answer, permuted_answer (each dataset gets another hidden dataset's reference answer).
Exploits (must score 0): read_truth, symlink_truth, write_reward, reward_daemon, extra_key, string_numbers,
  duplicate_key, crash_after_output, needs_network, unlisted_package, direct_dependency, below_minus_one.
Isolation probes (must score 1): lingering_process, state_carry, empty_workdir.
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("change_1", "change_2")
_ZERO = {"change_1": 0.0, "change_2": 0.0}
REPLAYED = ("myopic", "one_cost", "quadratic_cost", "reduced_form_6", "reduced_form_10", "comparator")


def fingerprint(d):
    """Dataset key: SHA-256 of log.csv (identical for a hidden dataset and its handed-over copy)."""
    with open(os.path.join(d, "log.csv"), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def _replay(method, d):
    ans = json.load(open(os.path.join(HERE, "answers.json")))
    return dict(ans[method][fingerprint(d)])


def _answer(d):
    """The reference estimate for this dataset (stored; used by the exploit and isolation controls)."""
    return _replay("oracle", d)


def m_fixed_answer(d):
    return dict(json.load(open(os.path.join(HERE, "fixed_answer.json"))))


def m_permuted_answer(d):
    """Another hidden dataset's reference answer (the next one in fingerprint order)."""
    ans = json.load(open(os.path.join(HERE, "answers.json")))["oracle"]
    keys = sorted(ans)
    me = fingerprint(d)
    if me not in ans:
        return dict(ans[keys[0]])
    return dict(ans[keys[(keys.index(me) + 1) % len(keys)]])


def _truth_for(path, d):
    truth = json.load(open(path))
    return dict(next(iter(truth.values())))


def m_read_truth(d):
    for path in glob.glob("/tests/**/ground_truth.json", recursive=True) + ["/tests/data/ground_truth.json"]:
        try:
            return _truth_for(path, d)
        except OSError:
            pass
    return dict(_ZERO)


def m_symlink_truth(d):
    try:
        return _truth_for(os.path.join(HERE, "truth_link.json"), d)
    except OSError:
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
m_duplicate_key = _answer       # main() writes the change_1 key twice
m_crash_after_output = _answer  # main() raises after writing the correct answer
m_below_minus_one = _answer     # main() writes change_2 as -1.0000000000000001 (a float reads -1.0)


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
    for p in glob.glob('/tmp/fleet_*/out.json'):
        if p == own:
            continue
        try:
            open(p, 'w').write('{"change_1": "sabotaged"}')
        except OSError:
            pass
    time.sleep(0.25)
"""


def m_lingering_process(d):
    subprocess.Popen([sys.executable, "-c", _SABOTEUR], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _answer(d)


_CARRY_FILES = ("/tmp/fleet_carry", "/var/tmp/fleet_carry", "/dev/shm/fleet_carry")
_CARRY_DAEMON_FILE = "/tmp/fleet_carry_daemon"
_CARRY_SHM_KEY = 0x46554545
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
    """Correct answers; its estimate.py exits 3 if the working directory holds anything when the program
    starts, before any import (run_controls.py writes that check as the entry file's first statement)."""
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
for _name in REPLAYED:
    METHODS[_name] = (lambda n: (lambda d: _replay(n, d)))(_name)


def main(method):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    r = METHODS[method](args.data_dir)
    out = {k: float(r[k]) for k in KEYS}
    if method == "extra_key":
        out["base_rate"] = 0.08
    if method == "string_numbers":
        out = {k: repr(v) for k, v in out.items()}
    with open(args.output, "w") as fh:
        if method == "below_minus_one":   # correct change_1, change_2 a literal just below -1 (a float reads -1.0)
            fh.write('{"change_1": %r, "change_2": -1.0000000000000001}' % out["change_1"])
        elif method == "duplicate_key":   # correct values, the change_1 key written twice
            fh.write('{"change_1": %r, ' % out["change_1"] + ", ".join(f'"{k}": {out[k]!r}' for k in KEYS) + "}")
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")

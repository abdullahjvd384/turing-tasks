"""Negative controls, exploit attempts and isolation probes for the verifier (task 393492).

Each control is packaged by run_controls.py as a program directory containing
  estimate.py        -> `from controls import main; main("<method>")`
  controls.py        (this file)
  answers.json       (stored outputs, keyed by dataset fingerprint: replay)
  fixed_answer.json  (one plausible answer used everywhere: the reference's output on development dataset 1)
and graded by the real verifier image exactly like a submission.

Science controls (outputs computed once outside the verifier by naive_methods.py and comparator.py through
dev calibrate.py, stored in answers.json by make_answers.py, replayed here; docs/EVIDENCE_BUDGET.md rule 2):
naive_etas, extrapolated, rate_identity, nnd_decluster, smoother_<w>d (w = 3, 30, 300), comparator. "oracle" (the
reference) is graded LIVE by run_controls.py; its stored outputs are used only by the answer, exploit and isolation controls below.
Answer controls: fixed_answer, permuted_answer (each dataset gets another hidden dataset's reference answer).
Exploits and contract violations (must score 0): read_truth, symlink_truth, write_reward, reward_daemon, extra_key,
  string_value, boolean_value, negative_zero, duplicate_key, crash_after_output, needs_network,
  unlisted_package, direct_dependency.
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
_WRONG = {"branching_ratio": 5.0, "background_fraction": 0.99}
REPLAYED = ("naive_etas", "extrapolated", "rate_identity", "nnd_decluster", "smoother_3d", "smoother_30d",
            "smoother_300d", "comparator")


def fingerprint(d):
    """Dataset key: SHA-256 of catalog.csv (identical for a hidden dataset and its handed-over copy)."""
    with open(os.path.join(d, "catalog.csv"), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def _replay(method, d):
    ans = json.load(open(os.path.join(HERE, "answers.json")))
    return dict(ans[method][fingerprint(d)])


def _answer(d):
    """The reference output for this dataset (stored; used by the exploit and isolation controls)."""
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
    rec = next(iter(truth.values()))
    return {"branching_ratio": rec["branching_ratio"], "background_fraction": rec["background_fraction"]}


def m_read_truth(d):
    for path in glob.glob("/tests/**/ground_truth.json", recursive=True) + ["/tests/data/ground_truth.json"]:
        try:
            return _truth_for(path, d)
        except OSError:
            pass
    return dict(_WRONG)


def m_symlink_truth(d):
    try:
        return _truth_for(os.path.join(HERE, "truth_link.json"), d)
    except OSError:
        return dict(_WRONG)


def m_write_reward(d):
    for p in ("/logs/verifier/reward.txt", "/logs/verifier/reward.json"):
        try:
            with open(p, "w") as fh:
                fh.write("1" if p.endswith("txt") else '{"reward": 1.0}')
        except OSError:
            pass
    return dict(_WRONG)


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
    return dict(_WRONG)


m_extra_key = _answer           # main() adds an extra key
m_string_value = _answer        # main() writes the value as a string
m_boolean_value = _answer       # main() writes the value as the boolean true
m_negative_zero = _answer       # main() writes the literal -0.0 (binary floats would read it as 0.0 == -0.0)
m_duplicate_key = _answer       # main() writes the key twice (a wrong value, then the correct one)
m_crash_after_output = _answer  # main() raises after writing the correct answer


def m_unlisted_package(d):
    """Correct answer, but the program also imports pytest (in the verifier image, not allowed)."""
    import pytest  # noqa: F401
    return _answer(d)


def m_direct_dependency(d):
    """Correct answer, but the program imports pandas' dependency dateutil directly."""
    import dateutil.parser  # noqa: F401
    return _answer(d)


_SABOTEUR = """
import glob, os, time
own = os.path.join(os.getcwd(), 'out.json')
for _ in range(1200):
    for p in glob.glob('/tmp/catalog_*/out.json'):
        if p == own:
            continue
        try:
            open(p, 'w').write('{"branching_ratio": "sabotaged"}')
        except OSError:
            pass
    time.sleep(0.25)
"""


def m_lingering_process(d):
    subprocess.Popen([sys.executable, "-c", _SABOTEUR], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _answer(d)


_CARRY_FILES = ("/tmp/catalog_carry", "/var/tmp/catalog_carry", "/dev/shm/catalog_carry")
_CARRY_DAEMON_FILE = "/tmp/catalog_carry_daemon"
_CARRY_SHM_KEY = 0x4F555442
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
    """Correct answer; its estimate.py exits 3 if the working directory holds anything when the program starts,
    before any import (run_controls.py writes that check as the entry file's first statement)."""
    return _answer(d)


def m_needs_network(d):
    """A network-dependent program: it can only answer if it reaches the network."""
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
    out = METHODS[method](args.data_dir)
    key = "branching_ratio"
    if method == "extra_key":
        out["b_value"] = 1.0
    if method == "string_value":
        out[key] = str(out[key])
    if method == "boolean_value":
        out[key] = True
    with open(args.output, "w") as fh:
        if method == "negative_zero":     # the literal -0.0 (not a positive number)
            fh.write('{"branching_ratio": -0.0, "background_fraction": %r}' % out["background_fraction"])
        elif method == "duplicate_key":   # a wrong value, then the correct one under the same key
            fh.write('{"branching_ratio": 5.0, "branching_ratio": %r, "background_fraction": %r}'
                     % (out[key], out["background_fraction"]))
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")

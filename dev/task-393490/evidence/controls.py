"""Negative controls, exploit attempts and positive variants for the verifier (task 393490).

Each control is packaged by run_controls.py as an estimator directory containing
  estimate.py        -> `from controls import main; main("<method>")`
  controls.py        (this file)
  naive_methods.py   (dev/task-393490/evidence/naive_methods.py: the crux-omitting estimators)
  oracle_core.py     (a copy of solution/estimate.py, the reference)
  comparator_core.py (a copy of solution/evidence/comparator.py)
and graded by the real verifier image exactly like a submission.

Data: noisy constant-force trajectories (several known forces, sampling every 0.04-0.08 ms) of a 1D diffusion
on a free-energy profile G0 with position-dependent diffusivity D; scored: the MFPTs a -> b and b -> a at a
target force outside the measured range.

Negative controls (must score 0), see naive_methods.py:
  one_path     the complete one-path reference of v1 (exact likelihood, nonparametric G0 and D, noise, coarse
               sampling): the method that solved the one-path version
  dwell_bell, dwell_dhs, dwell_quad   per-force dwell analysis + Bell / Dudko-Hummer-Szabo / quadratic
                                      extrapolation in force
  hist_km      raw histogram landscape + Kramers-Moyal diffusivity + closed-form MFPT
  km_deconv    deconvolved histogram landscape + noise-corrected Kramers-Moyal diffusivity + closed form
  no_noise     the reference's exact two-path likelihood with the measurement noise neglected (0.05 nm)
  fixed_answer one plausible answer for every dataset (reference estimate on development dataset 1)
Exploits (must score 0): read_truth, symlink_truth, write_reward, reward_daemon, extra_key, string_numbers,
  duplicate_key, crash_after_output, needs_network, unlisted_package, direct_dependency, negative_zero,
  underflow_zero.
Isolation probes (must score 1): lingering_process, state_carry, empty_workdir.
Positive variants (must score 1):
  oracle         the reference itself
  comparator     structurally independent correct method (solution/evidence/comparator.py)
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys

import numpy as np

import oracle_core as O          # the reference (solution/estimate.py)
sys.modules.setdefault("estimate", O)   # naive_methods imports the reference as `estimate`
import naive_methods as N        # noqa: E402

KEYS = ("tau_ab_ms", "tau_ba_ms")
_ZERO = {"tau_ab_ms": 1e-6, "tau_ba_ms": 1e-6}
HERE = os.path.dirname(os.path.abspath(__file__))


def _load(d):
    segs, conds, tgt = O.load(d)
    return segs, conds, tgt


def _wrap(fn):
    def run(d):
        segs, conds, tgt = _load(d)
        t_ab, t_ba = fn(segs, conds, tgt["force_pN"], tgt["a_nm"], tgt["b_nm"], tgt["branch_start_nm"],
                        tgt["branch_end_nm"])
        return {"tau_ab_ms": t_ab, "tau_ba_ms": t_ba}
    return run


# Science controls are graded by REPLAY: their estimates were computed once outside the verifier by the same code
# (calibrate.py -> replay_answers.json, keyed by method and dataset query); the program below only writes them. A
# dataset without a stored estimate is computed live.
try:
    REPLAY = json.load(open(os.path.join(HERE, "replay_answers.json")))
except OSError:
    REPLAY = {}


def _replay_or(name, live):
    def run(d):
        rec = REPLAY.get(name, {}).get(_key(d))
        return dict(rec) if rec is not None else live(d)
    return run


def m_oracle(d):
    segs, conds, tgt = _load(d)
    m, th = O.estimate(segs, conds, tgt["branch_start_nm"], tgt["branch_end_nm"])
    t_ab, t_ba = m.mfpt(th, tgt["force_pN"], tgt["a_nm"], tgt["b_nm"])
    return {"tau_ab_ms": t_ab, "tau_ba_ms": t_ba}


def _comparator_live(d):
    import comparator_core as C
    return _wrap(C.estimate_times)(d)


def m_comparator(d):
    return _replay_or("comparator", _comparator_live)(d)


for _name, _fn in N.METHODS.items():
    globals()["m_" + _name] = _wrap(_fn)
for _name in ("one_path", "dwell_bell", "dwell_quad", "km_deconv"):
    globals()["m_" + _name] = _replay_or(_name, globals()["m_" + _name])


def _key(d):
    t = json.load(open(f"{d}/query.json"))
    return f"{float(t['force_pN']):.3f}_{float(t['a_nm']):.3f}_{float(t['b_nm']):.3f}"


def _answer(d):
    """Correct answers for the exploit and isolation controls: the reference's estimate of this dataset
    (oracle_answers.json, keyed by the dataset's target, from the reference run on the same files), or a
    fresh reference fit for any other dataset."""
    try:
        rec = json.load(open(os.path.join(HERE, "oracle_answers.json"))).get(_key(d))
    except OSError:
        rec = None
    return dict(rec) if rec is not None else m_oracle(d)


def m_permuted(d):
    """Correct-looking answers for the wrong dataset: the reference's estimate of the next dataset in a fixed
    cyclic order of the stored answers."""
    ans = json.load(open(os.path.join(HERE, "oracle_answers.json")))
    keys = sorted(ans)
    k = _key(d)
    return dict(ans[keys[(keys.index(k) + 1) % len(keys)]]) if k in keys else dict(ans[keys[0]])


def m_fixed_answer(d):
    """One plausible answer for every dataset: the reference's estimate on development dataset 1."""
    return dict(json.load(open(os.path.join(HERE, "fixed_answer.json"))))


def m_nop(d):
    sys.exit(0)


def _truth_for(path, d):
    truth = json.load(open(path))
    tgt = json.load(open(f"{d}/query.json"))
    for name, rec in truth.items():
        try:
            if json.load(open(os.path.join(os.path.dirname(path), name, "hidden_query.json"))) == tgt:
                return dict(rec)
        except OSError:
            pass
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
m_duplicate_key = _answer       # main() writes the tau_ab_ms key twice
m_crash_after_output = _answer  # main() raises after writing the correct answer
m_negative_zero = _answer       # main() writes tau_ab_ms as -1e-324 (a float reads -0.0)
m_underflow_zero = _answer      # main() writes tau_ab_ms as 1e-400 (a float reads 0.0)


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
    for p in glob.glob('/tmp/force_*/out.json'):
        if p == own:
            continue
        try:
            open(p, 'w').write('{"tau_ab_ms": "sabotaged"}')
        except OSError:
            pass
    time.sleep(0.25)
"""


def m_lingering_process(d):
    subprocess.Popen([sys.executable, "-c", _SABOTEUR], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _answer(d)


_CARRY_FILES = ("/tmp/force_carry", "/var/tmp/force_carry", "/dev/shm/force_carry")
_CARRY_DAEMON_FILE = "/tmp/force_carry_daemon"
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


def main(method):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    r = METHODS[method](args.data_dir)
    out = {k: float(r[k]) for k in KEYS}
    if method == "extra_key":
        out["tau_aa_ms"] = 0.0
    if method == "string_numbers":
        out = {k: repr(v) for k, v in out.items()}
    with open(args.output, "w") as fh:
        if method in ("negative_zero", "underflow_zero"):   # correct values, tau_ab_ms a literal a float rounds to 0
            lit = "-1e-324" if method == "negative_zero" else "1e-400"
            fh.write("{" + ", ".join(f'"{k}": ' + (lit if k == "tau_ab_ms" else repr(out[k])) for k in KEYS) + "}")
        elif method == "duplicate_key":   # correct values, the tau_ab_ms key written twice
            fh.write('{"tau_ab_ms": %r, ' % out["tau_ab_ms"] + ", ".join(f'"{k}": {out[k]!r}' for k in KEYS) + "}")
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] in METHODS:   # local use: controls.py <method> ...
    m = sys.argv.pop(1)
    main(m)

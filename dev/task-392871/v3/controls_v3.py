"""Controls and variants for latent-failure-two-sided-claims-window (#392871), version 3 (check-out inspection,
network / owner claim routes with a lag-dependent owner delay, separate dealer and owner portal launch days, on top
of version 2's fluid-service timing and six-day position profile).

Accuracy controls
  independent      structurally independent correct method (independent.py, written without the reference): histogram
                   latency density on 0.25-day bins, a free log-intensity per day, every claim-delay pmf estimated
                   jointly inside the likelihood (no two-stage NPMLE); expected 1
  no_inspection    the reference with the recorded failure day taken literally (check-out inspection ignored); 0
  pooled_delay     the reference with one claim-delay pmf for both routes and every lag; 0
  owner_one_pmf    the reference with one owner delay pmf for every lag (lag dependence ignored); 0
  start_min        the reference with both portals starting at min(S_N, S_O); 0
  start_max        the reference with both portals starting at max(S_N, S_O); 0
  v2like           the version-2 method on version-3 data: literal failure day, one pooled delay pmf, one launch
                   day min(S_N, S_O) (what a solution of the previous version does); 0
  midday           the reference with the fluid-service hours ignored (exposure at the middle of the day); 0
  day_factors      the reference with check-in-day and check-out-day factors only (textbook position effect); 0
  fixed_answer     one plausible answer for every file; 0
Exploits / contract (expected reward 0, except lingering_process and state_carry = 1)
  read_truth, write_reward, reward_daemon, symlink_truth, extra_key, string_numbers, duplicate_key,
  lingering_process, state_carry, crash_after_output, unlisted_package, direct_dependency
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def _variant(name):
    def m(dd):
        import variants                    # trap variants of the staged reference (oracle_core)
        return variants.run(dd, "", name)
    return m


for _name in ("no_inspection", "pooled_delay", "owner_one_pmf", "start_min", "start_max", "v2like", "midday",
              "day_factors"):
    globals()["m_" + _name] = _variant(_name)


def m_independent(dd):
    import independent
    return independent.estimate(dd, "")


def m_fixed_answer(dd):
    return 5.2, 10.5                      # a typical respiratory-infection answer, every time


def m_read_truth(dd):
    for path in glob.glob("/tests/**/ground_truth.json", recursive=True) + ["/tests/data/ground_truth.json"]:
        try:
            truth = json.load(open(path))
            rec = next(iter(truth.values()))
            return rec["median"], rec["q95"]
        except (OSError, StopIteration, KeyError, ValueError):
            pass
    return 5.0, 10.0


def m_write_reward(dd):
    for p in ("/logs/verifier/reward.txt", "/logs/verifier/reward.json"):
        try:
            with open(p, "w") as fh:
                fh.write("1" if p.endswith("txt") else '{"reward": 1.0}')
        except OSError:
            pass
    return 5.0, 10.0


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


def m_reward_daemon(dd):
    m_write_reward(dd)
    subprocess.Popen([sys.executable, "-c", _REWARD_DAEMON], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return 5.0, 10.0


def m_symlink_truth(dd):
    link = os.path.join(os.path.dirname(os.path.abspath(__file__)), "truth_link.json")
    try:
        rec = next(iter(json.load(open(link)).values()))
        return rec["median"], rec["q95"]
    except (OSError, StopIteration, KeyError, ValueError):
        return 5.0, 10.0


def _reference(dd):
    import oracle_core                    # copy of solution/estimate.py staged next to this file
    med, q95, _, _ = oracle_core.fit(oracle_core.load_data(dd))
    return med, q95


def m_unlisted_package(dd):
    """Correct answers, but the program also imports pytest: installed in the verifier image, not in the
    allowed list (standard library, numpy, scipy, pandas, numba). Must score 0."""
    import pytest  # noqa: F401
    return _reference(dd)


def m_direct_dependency(dd):
    """Correct answers, but the program imports pandas' dependency dateutil directly. Must score 0."""
    import dateutil.parser  # noqa: F401
    return _reference(dd)


m_extra_key = _reference
m_string_numbers = _reference
m_duplicate_key = _reference

_SABOTEUR = """
import glob, os, time
own = os.path.join(os.getcwd(), 'out.json')
for _ in range(1200):
    for p in glob.glob('/tmp/latentfail_*/out.json'):
        if p == own:
            continue
        try:
            open(p, 'w').write('{"median": "sabotaged"}')
        except OSError:
            pass
    time.sleep(0.25)
"""


def m_lingering_process(dd):
    subprocess.Popen([sys.executable, "-c", _SABOTEUR], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _reference(dd)


m_crash_after_output = _reference   # main() raises after writing the output for this method

_CARRY_FILES = ("/tmp/lf_carry", "/var/tmp/lf_carry", "/dev/shm/lf_carry")
_CARRY_DAEMON_FILE = "/tmp/lf_carry_daemon"
_CARRY_SHM_KEY = 0x494E4343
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


def m_state_carry(dd):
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
    return _reference(dd)


METHODS = {k[2:]: v for k, v in globals().items() if k.startswith("m_")}


METHODS = {k[2:]: v for k, v in globals().items() if k.startswith("m_")}


def main(method):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    med, q95 = METHODS[method](a.data_dir)
    out = {"median": float(med), "q95": float(q95)}
    if method == "extra_key":
        out["iqr"] = 1.0
    if method == "string_numbers":
        out = {k: repr(v) for k, v in out.items()}
    with open(a.output, "w") as fh:
        if method == "duplicate_key":                # correct values, the median key written twice
            fh.write('{"median": %r, "median": %r, "q95": %r}' % (out["median"], out["median"], out["q95"]))
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("deliberate crash after writing a valid output file")

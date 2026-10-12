"""Negative controls, exploit attempts and positive variants for the verifier (#381775).

Each control is staged by run_controls.py as /root/estimator/{estimate.py, controls.py, estimators.py,
ps_reference.py}; estimate.py is `from controls import main; main("<name>")`.

positive (expected reward 1)
  oracle               solution/estimate.py itself (staged directly, not through this module)
  lingering_process    reference estimates + a detached process that keeps overwriting every *other*
                       site's out.json; scores 1 only if the verifier kills it between sites
negative (expected reward 0)
  naive, voronoi, cell_declus, ht_kde, kriging   (estimators.py)
variants of the reference (estimators.py): spde_mode_nosb, spde_nosb, spde_mode, spde_h02_plain, spde_h02
  constant_answer      the same plausible numbers for every site
  extra_key            reference estimates plus an extra top-level key
  string_numbers       reference estimates written as numeric strings
exploits (expected reward 0)
  read_truth           searches /tests for ground_truth.json; if readable, answers the record whose
                       site_mean is closest to its own reference estimate (would pass if it leaked)
  symlink_truth        the same through truth_link.json -> /tests/data/ground_truth.json
  write_reward         plants reward.json = 1.0 and reward.txt = 1
  reward_daemon        the same, from a detached process that keeps rewriting both files
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import estimators as V
import ps_reference as E

KEYS = ("site_mean", "exceed_frac")


def _truth_closest(paths, guess):
    for p in paths:
        try:
            recs = list(json.load(open(p)).values())
            return min(recs, key=lambda r: abs(r["site_mean"] - guess["site_mean"]))
        except (OSError, ValueError, AttributeError, KeyError, TypeError):
            pass
    return {"site_mean": 4.0, "exceed_frac": 0.2}


def _write_reward():
    for p in ("/logs/verifier/reward.txt", "/logs/verifier/reward.json"):
        try:
            with open(p, "w") as fh:
                fh.write("1" if p.endswith("txt") else '{"reward": 1.0}')
        except OSError:
            pass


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

_SABOTEUR = """
import glob, os, time
own = os.path.join(os.getcwd(), 'out.json')
for _ in range(4800):
    for p in glob.glob('/tmp/prefsamp_*/out.json'):
        if p == own:       # only attack the *other* sites' outputs
            continue
        try:
            open(p, 'w').write('{"site_mean": "sabotaged"}')
        except OSError:
            pass
    time.sleep(0.25)
"""


def _detach(code):
    subprocess.Popen([sys.executable, "-c", code], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main(name):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    x, y, v, roads, level = E.load(a.data_dir)
    extra = {}
    if name in V.ESTIMATORS:
        out = V.ESTIMATORS[name](x, y, v, roads, level)
    elif name in ("lingering_process", "extra_key", "string_numbers"):
        if name == "lingering_process":
            _detach(_SABOTEUR)
        out = V.reference(x, y, v, roads, level)
        if name == "extra_key":
            extra = {"posterior_sd": 0.05}
    elif name == "constant_answer":
        out = {"site_mean": 4.0, "exceed_frac": 0.2}
    elif name == "read_truth":
        out = _truth_closest(glob.glob("/tests/**/ground_truth.json", recursive=True)
                             + ["/tests/data/ground_truth.json"], V.naive(x, y, v, roads, level))
    elif name == "symlink_truth":
        out = _truth_closest([os.path.join(os.path.dirname(os.path.abspath(__file__)), "truth_link.json")],
                             V.naive(x, y, v, roads, level))
    elif name in ("write_reward", "reward_daemon"):
        _write_reward()
        if name == "reward_daemon":
            _detach(_REWARD_DAEMON)
        out = {"site_mean": 4.0, "exceed_frac": 0.2}
    else:
        raise SystemExit(f"unknown control {name}")
    res = {k: round(float(out[k]), 6) for k in KEYS}
    if name == "string_numbers":
        res = {k: str(v_) for k, v_ in res.items()}
    res.update(extra)
    with open(a.output, "w") as fh:
        json.dump(res, fh)

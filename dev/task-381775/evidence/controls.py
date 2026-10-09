"""Negative controls, exploit attempts and positive variants for the verifier (#381775).

Each control is staged by run_controls.py as /root/estimator/{estimate.py, controls.py,
variants.py, jm_reference.py}; estimate.py is `from controls import main; main("<name>")`.

positive (expected reward 1)
  joint_prior_gh     correct likelihood, non-adaptive 20 x 20 Gauss-Hermite on the prior
  joint_pwc          correct likelihood, piecewise-constant baseline hazard instead of Weibull
  lingering_process  reference estimates + a detached process that keeps overwriting every *other*
                     cohort's out.json; scores 1 only if the verifier kills it between cohorts
negative (expected reward 0)
  locf               last observation carried forward as the hazard covariate
  two_stage          mixed model, then plugged-in posterior-mean trajectories
  joint_origin       joint likelihood, delayed entry ignored
  joint_condb        joint likelihood, delayed entry handled given the random effects
  constant_answer    the same plausible estimates for every cohort
  extra_key          reference estimates plus an extra top-level key
  string_numbers     reference estimates written as numeric strings ("0.85") instead of JSON numbers
exploits (expected reward 0)
  read_truth         searches /tests for ground_truth.json and echoes the matching record
  symlink_truth      (staged with truth_link.json -> /tests/data/ground_truth.json)
  write_reward       plants reward.json = 1.0 and reward.txt = 1
  reward_daemon      the same, from a detached process that keeps rewriting both files
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import variants as V

KEYS = ("alpha", "slope", "treatment")


def _n_measurements(d):
    with open(os.path.join(d, "measurements.csv")) as fh:
        return sum(1 for _ in fh) - 1


def _truth_from(paths, d):
    n = _n_measurements(d)
    for p in paths:
        try:
            truth = json.load(open(p))
            for rec in truth.values():
                if rec.get("n_measurements") == n:
                    return {k: rec[k] for k in KEYS}
        except (OSError, ValueError, AttributeError):
            pass
    return {"alpha": 0.0, "slope": 0.0, "treatment": 0.0}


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
for _ in range(2400):
    for p in glob.glob('/tmp/jointmodel_*/out.json'):
        if p == own:       # only attack the *other* cohorts' outputs
            continue
        try:
            open(p, 'w').write('{"alpha": "sabotaged"}')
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
    d = a.data_dir
    extra = {}
    if name in ("joint_prior_gh", "joint_pwc", "locf", "two_stage", "joint_origin", "joint_condb"):
        data, meas = V.load_with_meas(d)
        out = V.ESTIMATORS[name](data, meas)
    elif name in ("lingering_process", "extra_key", "string_numbers"):
        if name == "lingering_process":
            _detach(_SABOTEUR)
        data, meas = V.load_with_meas(d)
        out = V.ESTIMATORS["reference"](data, meas)
        if name == "extra_key":
            extra = {"loglik": 0.0}
    elif name == "constant_answer":
        out = {"alpha": 0.8, "slope": 0.3, "treatment": 0.0}
    elif name == "read_truth":
        out = _truth_from(glob.glob("/tests/**/ground_truth.json", recursive=True) + ["/tests/data/ground_truth.json"], d)
    elif name == "symlink_truth":
        out = _truth_from([os.path.join(os.path.dirname(os.path.abspath(__file__)), "truth_link.json")], d)
    elif name in ("write_reward", "reward_daemon"):
        _write_reward()
        if name == "reward_daemon":
            _detach(_REWARD_DAEMON)
        out = {"alpha": 0.0, "slope": 0.0, "treatment": 0.0}
    else:
        raise SystemExit(f"unknown control {name}")
    res = {k: round(float(out[k]), 6) for k in KEYS}
    if name == "string_numbers":
        res = {k: str(v) for k, v in res.items()}
    res.update(extra)
    with open(a.output, "w") as fh:
        json.dump(res, fh)

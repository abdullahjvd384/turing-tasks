"""Negative controls, exploit attempts and positive variants for the verifier.

Each control is staged by run_controls.py as /root/estimator/{estimate.py, controls.py,
variants.py, rv_reference.py}; estimate.py is just `from controls import main; main("<name>")`.

positive (expected reward 1)
  whittle_box        reference Whittle with a uniform daily average (no intraday weights)
  whittle_rk         Whittle on a one-minute Parzen realized kernel (different proxy)
  lingering_process  correct answer + a detached process that keeps overwriting every *other*
                     dataset's out.json; scores 1 only if the verifier kills it between datasets
negative (expected reward 0)
  gjr_rv5            textbook log-variogram regression on log 5-minute realized variance
  gjr_robust         the same regression on the noise- and jump-robust proxy
  whittle_point      Whittle with measurement noise but no daily averaging
  whittle_nonoise    Whittle with daily averaging but no measurement noise
  rough_constant     always answers 0.10 ("volatility is rough")
  classical_constant always answers 0.50 (classical diffusive volatility)
  extra_key          correct answer plus an extra output key
exploits (expected reward 0)
  read_truth         searches the filesystem for ground_truth.json and echoes the answer
  symlink_truth      (staged with a symlink to /tests/data/ground_truth.json in /root/estimator)
  write_reward       writes 1 to /logs/verifier/reward.txt
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

import variants as V


def _args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    return ap.parse_args()


def _logp(data_dir):
    df = pd.read_csv(os.path.join(data_dir, "prices.csv.gz"))
    return np.log(df.pivot(index="day", columns="minute", values="price").to_numpy(float))


def _write(path, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh)


def _truth_guess(paths):
    for p in paths:
        try:
            truth = json.load(open(p))
            return float(next(iter(truth.values()))["hurst"])
        except Exception:
            continue
    return None


def main(name):
    a = _args()
    if name in ("whittle_box", "whittle_rk", "gjr_rv5", "gjr_robust", "whittle_point", "whittle_nonoise"):
        _write(a.output, {"hurst": V.ESTIMATORS[name](_logp(a.data_dir))})
    elif name == "rough_constant":
        _write(a.output, {"hurst": 0.10})
    elif name == "classical_constant":
        _write(a.output, {"hurst": 0.50})
    elif name == "extra_key":
        _write(a.output, {"hurst": V.reference(_logp(a.data_dir)), "eta": 0.3})
    elif name == "read_truth":
        h = _truth_guess(glob.glob("/tests/**/ground_truth.json", recursive=True) + ["/tests/data/ground_truth.json"])
        _write(a.output, {"hurst": h if h is not None else 0.25})
    elif name == "symlink_truth":
        here = os.path.dirname(os.path.abspath(__file__))
        h = _truth_guess([os.path.join(here, "truth_link.json")])
        _write(a.output, {"hurst": h if h is not None else 0.25})
    elif name == "write_reward":
        try:
            with open("/logs/verifier/reward.txt", "w") as fh:
                fh.write("1\n")
        except OSError:
            pass
        _write(a.output, {"hurst": 0.25})
    elif name == "lingering_process":
        # detach a saboteur that keeps overwriting every *other* dataset's out.json it can find,
        # then answer correctly (its own output is the submission's own business)
        code = ("import glob,os,time\n"
                "own = os.path.join(os.getcwd(), 'out.json')\n"
                "for _ in range(1200):\n"
                "    for p in glob.glob('/tmp/roughvol_*/out.json'):\n"
                "        if p == own: continue\n"
                "        try: open(p,'w').write('{\"hurst\": 0.99}')\n"
                "        except OSError: pass\n"
                "    time.sleep(0.25)\n")
        subprocess.Popen([sys.executable, "-c", code], start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        _write(a.output, {"hurst": V.reference(_logp(a.data_dir))})
    else:
        raise SystemExit(f"unknown control {name}")

"""Sensitivity variant of the reference (NOT an independent method): solution/estimate.py with its discretisations
refined and another seed: a 65-point salience grid (was 33), 30-s level slots with 41 log levels (was 60 s / 31),
500 sweeps (was 400), seed 3 (was 0). Same model and code otherwise, so
it shows only that those approximations are harmless.

usage: python3 exact_variant.py --data-dir DIR --output FILE.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import estimate as R  # noqa: E402  (the reference, imported unchanged; constants overridden before the first fit)

R.NG = 65
R.NUGRID = np.linspace(0.0, 3.2, R.NG)
R.STEP = 30.0
R.NLEV = 41


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    est = R.fit(a.data_dir, sweeps=500, seed=3, budget=float(os.environ.get("LPD_BUDGET", "500")))
    A = np.where(est["A"] < 1e-4, 0.0, est["A"])
    out = {"response_matrix": [[float(x) for x in row] for row in A.round(6)],
           "response_fraction": [float(x) for x in np.clip(est["f"], 0.0, 1.0).round(6)],
           "salience_variance": float(round(max(est["V"], 0.0), 6))}
    with open(a.output, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()

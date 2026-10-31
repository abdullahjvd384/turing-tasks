"""Correct alternative without the reference's approximations (graded by the real verifier as the control
`exact_variant`; README, Verification). Same model and algorithm as ../estimate.py, with
  * no cap on the size of a co-evoked cluster (the reference allows at most 10 followers per cause;
    NMAX = 40 here, above every generated cluster),
  * the co-evoked window widened by 1.5 ms to 2.0015 s, so that a follower whose delay is just under 2 s
    is still eligible after both times were rounded to the millisecond,
  * a 30-s level step (reference: 60 s) and a 61-point log grid (reference: 41),
  * a salience grid of 97 points on [0, 12] (reference: 41 points on [0, 10]),
  * a different random seed and 700 sweeps (reference: 600).

usage: python exact_variant.py --data-dir DIR --output FILE.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import estimate as R              # noqa: E402  the reference (numba functions compile at first call)

R.NMAX = 40
R.W = 2.0015
R.DT = 30.0
R.Q = 61
R.GRID = np.linspace(0.0, 12.0, 97)
R.NT = 120


def estimate(data_dir):
    est = R.fit(data_dir, sweeps=700, seed=7)
    A = [[float(x) if x >= 1e-4 else 0.0 for x in row] for row in est["A"]]
    return {"response_matrix": [[round(x, 6) for x in row] for row in A],
            "response_fraction": [round(min(max(float(x), 0.0), 1.0), 6) for x in est["f"]],
            "salience_variance": round(max(float(est["V"]), 0.0), 6)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w") as fh:
        json.dump(estimate(a.data_dir), fh, indent=1)

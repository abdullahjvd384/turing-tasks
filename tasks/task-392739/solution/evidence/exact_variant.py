"""Correct alternative without the reference's approximations (graded by the real verifier as the control
`exact_variant`; README, Verification). Same model and algorithm as ../estimate.py, with
  * no cap on the size of an alarm cluster (the reference allows at most 10 followers per exogenous call;
    NMAX = 40 here, above every generated cluster),
  * the alarm window widened by 1.5 ms to 2.0015 s, so that an alarm call whose delay is just under 2 s is
    still eligible after both times were rounded to the millisecond,
  * the silence function on 30 bins of 20 s (reference: 17 bins, 5 s wide at the start), the silence and
    intensity grid at 1 s (reference: 2 s) and 41 lag bins for the response exposure (reference: 25),
  * a 30-s level step (reference: 60 s) and a 61-point log grid (reference: 41),
  * a different random seed and 400 sweeps (reference: 300).

usage: python exact_variant.py --data-dir DIR --output FILE.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np                # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import estimate as R              # noqa: E402  the reference (numba functions compile at first call)

R.NMAX = 40
R.W = 2.0015
R.DT = 30.0
R.Q = 61
R.GDT = 1.0
R.SE = np.arange(0.0, 601.0, 20.0)
R.NSB = len(R.SE) - 1
R.LE = np.r_[0.0, 0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.5, 10.0, 12.5, 15.0, 20.0, 25.0,
             30.0, 40.0, 50.0, 60.0, 75.0, 90.0, 105.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 345.0,
             390.0, 435.0, 480.0, 510.0, 540.0, 570.0, 600.0]
R.NLB = len(R.LE) - 1
R.SWEEPS = 400


def estimate(data_dir):
    est = R.fit(data_dir, seed=7)
    A = [[float(x) if x >= 1e-4 else 0.0 for x in row] for row in est["A"]]
    return {"response_matrix": [[round(x, 6) for x in row] for row in A],
            "response_fraction": [round(min(max(float(x), 0.0), 1.0), 6) for x in est["f"]]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w") as fh:
        json.dump(estimate(a.data_dir), fh, indent=1)

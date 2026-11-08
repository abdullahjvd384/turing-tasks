"""Second correct alternative, graded live by the real verifier as the control `finer_grid`.

It keeps the reference's statistical model and code (solution/estimate.py) and halves the time step of the
level recursion (15 s instead of 30 s, so level changes are located twice as finely), uses an 81-point log-level
grid instead of 61, and runs with another seed. It is not independent of the reference: it is a sensitivity
check of the reference's discretisation, together with the Monte Carlo variation of the stochastic EM.

The reference's functions are compiled by numba at their first call and read the module constants then, so the
constants are changed before anything runs.

usage: python finer_grid_variant.py --data-dir DIR --output FILE.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import estimate as O  # noqa: E402  the reference

O.DT = 15.0
O.Q = 81


def estimate(data_dir):
    return O.estimate(data_dir, seed=7)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w") as fh:
        json.dump(estimate(a.data_dir), fh, indent=1)

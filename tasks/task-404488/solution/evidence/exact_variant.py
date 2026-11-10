"""Second correct alternative (graded by the real verifier, run live, as the control `exact_variant`; README,
Verification). NOT independent of the reference: it re-runs ../estimate.py (same model, same code) with a different,
still correct configuration of the salience step, so it checks that the reference's choices there are harmless:
  * LAW_MODE = "tilt": each sweep the salience law is the maximum-entropy law on the grid of [0, 8]^2 with the
    estimated moments (the reference: the EM-updated grid law tilted in Kullback-Leibler divergence to them),
  * MCUT = 2.5: the salience moments use the imputed responses later than 2.5 s (the reference: 2 s),
  * a different random seed (7; the reference: 0).
Everything else (sweeps, 540-s guard, level, kernel, co-evoked clusters) is the reference's.

usage: python3 exact_variant.py --data-dir DIR --output FILE.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import estimate as R              # noqa: E402  the reference (numba functions compile at first call)

R.LAW_MODE = "tilt"
R.MCUT = 2.5
SEED = 7


def estimate(data_dir):
    out, _ = R.estimate(data_dir, seed=SEED)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w") as fh:
        json.dump(estimate(a.data_dir), fh, indent=1)

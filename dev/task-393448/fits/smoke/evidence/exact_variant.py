"""Correct alternative 1 for hawk-alarm-silence: the reference (solution/estimate.py) without its approximations.

Same model and sampler as the reference; every discretisation is refined and the random stream differs:
  * intensity grid 1 s instead of 2 s (silence integrals and the level exposure);
  * psi on 30 bins of 30 s instead of 18 unequal bins;
  * peak-frequency histograms on 0.05-kHz bins instead of 0.1 kHz;
  * flock level on a 41-point log grid instead of 31;
  * response exposure at the midpoints of 40 lag bins instead of 25;
  * seed 1 instead of 0.
If the reference's numerics mattered, this variant would land elsewhere; it agrees within the tolerances.

usage: python3 exact_variant.py --data-dir DIR --output FILE.json
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))           # solution/ (or the deliverable's alt/ folder)
import estimate as E  # noqa: E402

E.PSI_EDGES = np.linspace(0.0, 900.0, 31)
E.FW = 0.05
E.NF = int(round((9.2 - E.F0) / E.FW))
E.NGRID = 41
E.LAG_EDGES = np.r_[np.array([0., .25, .5, .75, 1., 1.5, 2., 2.5, 3., 4., 5., 6., 7., 8.5, 10., 12., 14., 17., 20.,
                              24.]), np.geomspace(28.0, 480.0, 20)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    out = E.estimate(a.data_dir, seed=1, cell=1.0)
    with open(a.output, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()

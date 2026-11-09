"""Correct alternative 2 (sensitivity of the reference's discretisation), run live by the verifier as the control
`wide_block`.

NOT independent of the reference: it runs the reference's own model and code (../estimate.py) with every
discretisation choice changed: composite-likelihood blocks of 40 bars with stride 25 (reference: 30 / 15), the
martingale part propagated 50 bars back (reference: 40), and the daily profile on 27 knots, one every 15 minutes
(reference: 16 knots). It measures how much the reference's answers depend on these choices.

usage: python3 wide_block_variant.py --data-dir <DIR> --output <FILE>
(for a live verifier run it is installed as /root/estimator/estimate.py with the reference next to it as
reference_core.py)
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (HERE, os.path.join(HERE, "..")):
    if os.path.exists(os.path.join(cand, "reference_core.py")) or os.path.exists(os.path.join(cand, "estimate.py")):
        sys.path.insert(0, cand)
try:
    import reference_core as R      # live installation: /root/estimator/reference_core.py
except ImportError:
    import estimate as R            # in the repository: solution/estimate.py
import numpy as np  # noqa: E402

R.BLK, R.STRIDE, R.KC = 40, 25, 50
R.KQ = R.KC + R.BLK
R.NS = R.KM + R.BLK
R.LAG = np.abs(np.arange(R.NS)[:, None] - np.arange(R.NS)[None, :])
R.KNOTS = np.arange(0.0, 391.0, 15.0)
R.PHI = R.basis_bar_mass()
R.PHI_HAT = np.fft.rfft(R.PHI, n=R.NF_SHAPE, axis=1)


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    counts, mask = R.read_bars(os.path.join(a.data_dir, "bars.csv"))
    out, diag = R.estimate(counts, mask, t0 + R.TIME_GUARD)
    with open(a.output, "w") as fh:
        json.dump(out, fh)
    if os.environ.get("MBC_DEBUG"):
        print(json.dumps(dict(diag, seconds=round(time.time() - t0, 1))), file=sys.stderr)


if __name__ == "__main__":
    main()

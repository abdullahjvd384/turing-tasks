"""Worst |error| per file: A entry / spectral radius (signed) / endogenous fraction / abandoned share."""
import glob
import json
import os
import sys

import numpy as np

pat = sys.argv[1] if len(sys.argv) > 1 else "out/*.json"
for f in sorted(glob.glob(pat)):
    name = os.path.basename(f)[:-5]
    b = name.split("_")[0]
    datadir = sys.argv[2] if len(sys.argv) > 2 else "data"
    tp = f"{datadir}/{b}/truth.json"
    if not os.path.exists(tp):
        continue
    tr = json.load(open(tp)); r = json.load(open(f))
    A = np.asarray(r.get("A", r.get("branching_matrix")))
    At = np.asarray(tr["branching_matrix"])
    rho = max(abs(np.linalg.eigvals(A)))
    f_ = np.asarray(r.get("f", r.get("endogenous_fraction")))
    q = r.get("q", r.get("abandoned_share"))
    qe = np.abs(np.asarray(q) - tr["abandoned_share"]).max() if q is not None else float("nan")
    print(f"{name:22s} A {np.abs(A - At).max():.3f}  rho {rho - tr['spectral_radius']:+.3f}  "
          f"f {np.abs(f_ - tr['endogenous_fraction']).max():.3f}  q {qe:.3f}  secs {r.get('secs', 0):.0f}")

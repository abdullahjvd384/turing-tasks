"""Errors of fit outputs against their truth. usage: python evalv.py OUT_DIR [TOL_A TOL_RHO TOL_F TOL_S]
Output files are named <method>_<dataset>.json; the truth is <data_root>/<dataset>/truth.json with data_root
the parent of OUT_DIR. Prints max|dA|, d rho, max|df|, max|ds| (signed rho) and, with tolerances, the worst
check-to-tolerance ratio."""
import glob
import json
import os
import sys

import numpy as np

out_dir = sys.argv[1]
tol = [float(x) for x in sys.argv[2:6]] if len(sys.argv) >= 6 else None
root = os.path.dirname(os.path.abspath(out_dir))
rows = []
for f in sorted(glob.glob(os.path.join(out_dir, "*.json"))):
    tag = os.path.basename(f)[:-5]
    meth, ds = tag.split("_", 1)
    tr = json.load(open(os.path.join(root, ds, "truth.json"), encoding="utf-8"))
    r = json.load(open(f, encoding="utf-8"))
    A = np.asarray(r["branching_matrix"], float)
    rho = float(max(abs(np.linalg.eigvals(A))))
    dA = float(np.abs(A - np.asarray(tr["branching_matrix"])).max())
    dr = rho - tr["spectral_radius"]
    df = float(np.abs(np.asarray(r["endogenous_fraction"]) - tr["endogenous_fraction"]).max())
    ds_ = float(np.abs(np.asarray(r.get("fast_share", [0, 0, 0])) - tr["fast_share"]).max())
    ratio = max(dA / tol[0], abs(dr) / tol[1], df / tol[2], ds_ / tol[3]) if tol else float("nan")
    rows.append((meth, ds, dA, dr, df, ds_, ratio))
print(f"{'method':12s} {'dataset':14s} {'max|dA|':>8s} {'drho':>8s} {'max|df|':>8s} {'max|ds|':>8s} {'ratio':>6s}")
for m, d, *v in rows:
    print(f"{m:12s} {d:14s} " + " ".join(f"{x:8.4f}" for x in v[:4]) + f" {v[4]:6.2f}")

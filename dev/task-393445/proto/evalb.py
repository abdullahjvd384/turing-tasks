"""Errors of every bench output against truth: worst |dA|, d rho, worst |df|, worst |d fast share|."""
import glob
import json
import os
import sys

import numpy as np

rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1] if len(sys.argv) > 1 else "out", "*.json"))):
    tag = os.path.basename(f)[:-5]
    meth, b = tag.rsplit("_", 1)
    tr = json.load(open(f"data/{b}/truth.json"))
    r = json.load(open(f))
    A = np.asarray(r["branching_matrix"]); At = np.asarray(tr["branching_matrix"])
    rho = float(max(abs(np.linalg.eigvals(A))))
    dA = np.abs(A - At).max(); dr = rho - tr["spectral_radius"]
    df = np.abs(np.asarray(r["endogenous_fraction"]) - tr["endogenous_fraction"]).max()
    ds = np.abs(np.asarray(r["fast_share"]) - tr["fast_share"]).max() if "fast_share" in r else float("nan")
    dB = np.abs(np.asarray(r["decision_matrix"]) - tr["decision_matrix"]).max() if "decision_matrix" in r else float("nan")
    rows.append((meth, b, dA, dr, df, ds, dB, r.get("seconds", float("nan"))))
print(f"{'method':14s} {'file':4s} {'max|dA|':>8s} {'drho':>8s} {'max|df|':>8s} {'max|ds|':>8s} {'max|dB|':>8s} {'sec':>6s}")
for m, b, *v in rows:
    print(f"{m:14s} {b:4s} " + " ".join(f"{x:8.4f}" for x in v[:-1]) + f" {v[-1]:6.0f}")

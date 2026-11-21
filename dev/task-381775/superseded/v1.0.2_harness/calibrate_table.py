"""Tolerance rule: each tolerance is the smallest multiple of 0.005 that is at least 1.25 x the worst absolute error of
the correct methods over all calibration fits (exact decimal arithmetic).

usage: python calibrate_table.py TRUTH_ALL.json FIT.json ...   (fit names <method>_k<k>_hidden_<n>.json)
"""
import json
import os
import sys
from decimal import ROUND_CEILING, Decimal

import numpy as np

gt = json.load(open(sys.argv[1]))
rows = []
for f in sys.argv[2:]:
    parts = os.path.basename(f)[:-5].split("_")
    method, key = parts[0], "_".join(parts[1:])
    d = json.load(open(f)); t = gt[key]
    A = np.asarray(d["A"]); T = np.asarray(t["cascade_matrix"])
    rho = float(max(abs(np.linalg.eigvals(A))))
    rows.append(dict(method=method, fit=key, dA=float(abs(A - T).max()), drho=abs(rho - t["spectral_radius"]),
                     df=float(abs(np.asarray(d["f"]) - t["caused_fraction"]).max()), seconds=d.get("seconds")))
print("%-8s %-14s %8s %8s %8s %8s" % ("method", "fit", "max|dA|", "|drho|", "max|df|", "seconds"))
for r in sorted(rows, key=lambda r: (r["method"], r["fit"])):
    print("%-8s %-14s %8.4f %8.4f %8.4f %8s" % (r["method"], r["fit"], r["dA"], r["drho"], r["df"], r["seconds"]))
step = Decimal("0.005")
print("\nfits: %d (%s)" % (len(rows), ", ".join("%s %d" % (m, sum(r["method"] == m for r in rows))
                                              for m in sorted({r["method"] for r in rows}))))
for key, name in (("dA", "TOL_A"), ("drho", "TOL_RHO"), ("df", "TOL_F")):
    worst = max(r[key] for r in rows)
    w = Decimal(str(round(worst, 4)))
    tol = ((w * Decimal("1.25")) / step).to_integral_value(rounding=ROUND_CEILING) * step
    who = max(rows, key=lambda r: r[key])
    print("%s: worst %.4f (%s %s) -> 1.25 x %s = %s -> %s" % (name, worst, who["method"], who["fit"], w,
                                                              w * Decimal("1.25"), tol))

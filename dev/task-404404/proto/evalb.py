"""Tabulate bench fits against the truth: worst |dA|, d rho, worst |df|, relative dV.

usage: python evalb.py RESULT_DIR DATA_ROOT
  result files RESULT_DIR/<spec>__<tag>.json, truth DATA_ROOT/<spec>/truth.json
"""
import json
import sys
from pathlib import Path

import numpy as np

res, root = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for f in sorted(res.glob("*.json")):
    spec, tag = f.stem.split("__", 1)
    tr = json.load(open(root / spec / "truth.json"))
    r = json.load(open(f))
    if "response_matrix" in r:          # deliverable format (reference of #393474)
        A = np.asarray(r["response_matrix"]); fr = np.asarray(r["response_fraction"]); V = r.get("salience_variance", 0.0)
        rho = max(abs(np.linalg.eigvals(A)))
    else:
        A = np.asarray(r["A"]); fr = np.asarray(r["f"]); V = r.get("V", 0.0); rho = r["rho"]
    dA = np.abs(A - np.asarray(tr["A"])).max()
    drho = rho - tr["rho"]
    df = np.abs(fr - np.asarray(tr["f"])).max()
    dV = (V - tr["V"]) / tr["V"]
    rows.append((spec, tag, dA, drho, df, dV, V, tr["V"], r.get("seconds", float("nan"))))
print(f"{'spec':5s} {'tag':18s} {'max|dA|':>8s} {'drho':>8s} {'max|df|':>8s} {'dV/V':>7s} {'V':>6s} {'Vtrue':>6s} {'sec':>6s}")
for s, t, a, b, c, d, v, vt, sec in rows:
    print(f"{s:5s} {t:18s} {a:8.4f} {b:+8.4f} {c:8.4f} {d:+7.1%} {v:6.3f} {vt:6.3f} {sec:6.0f}")

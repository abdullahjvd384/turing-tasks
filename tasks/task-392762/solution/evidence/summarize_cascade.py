"""Per-dataset calibration table for #392762's scored quantities (cascade size K, load reduction R).
usage: python summarize_cascade.py calibration_runs.jsonl TOL_K TOL_R"""
import json, sys
from collections import defaultdict
import numpy as np
rows = [json.loads(l) for l in open(sys.argv[1])]
tk, tr = float(sys.argv[2]), float(sys.argv[3])
methods = [k for k in rows[0] if isinstance(rows[0][k], dict)]
print(f"tolerances: |dK| <= {tk}  |dR| <= {tr}\n")
print("| spec | method | fits | max|dK| p50 / max | max|dR| p50 / max | dataset pass rate |")
print("|---|---|---|---|---|---|")
by = defaultdict(list)
for r in rows:
    by[r["spec"]].append(r)
for spec in sorted(by):
    for m in methods:
        e = [r[m] for r in by[spec] if m in r]
        K = np.array([x["maxK"] for x in e]); R = np.array([x["maxR"] for x in e])
        ok = np.mean((K <= tk + 1e-12) & (R <= tr + 1e-12))
        print(f"| {spec} | {m} | {len(e)} | {np.median(K):.3f} / {K.max():.3f} | {np.median(R):.3f} / {R.max():.3f} | {100 * ok:.1f}% |")

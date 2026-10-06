"""Summarise calibrate.py output: per-spec signed-error mean/sd/p99/max and pass rates.

usage: python summarize_calibration.py calibration_runs.jsonl TOL_H [TOL_H ...]
"""
import json
import sys
from collections import defaultdict

import numpy as np

rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8")]
tols = [float(x) for x in sys.argv[2:]]
keys = ["reference", "whittle_box", "whittle_rk", "gjr_rv5", "gjr_robust", "whittle_point", "whittle_nonoise"]
by = defaultdict(list)
for r in rows:
    by[r["spec"]].append(r)
print(f"replicates per spec: {min(len(v) for v in by.values())}-{max(len(v) for v in by.values())}; "
      f"estimator errors: {sum(1 for r in rows for k in r if k.endswith('_error'))}\n")
print("| spec | H | " + " | ".join(keys) + " |")
print("|---|---|" + "---|" * len(keys))
for s in sorted(by):
    cells = []
    for k in keys:
        e = np.array([r[k] for r in by[s]], float)
        cells.append(f"{np.nanmean(e):+.3f} ± {np.nanstd(e):.3f} (max {np.nanmax(np.abs(e)):.3f})")
    print(f"| {s} | {by[s][0]['H']} | " + " | ".join(cells) + " |")
print("\ncells: mean signed error ± s.d. (max |error|)\n")
reps = sorted({r["rep"] for r in rows})
full = [rp for rp in reps if sum(1 for r in rows if r["rep"] == rp) == len(by)]
for tol in tols:
    print(f"tolerance {tol}: P(all {len(by)} hidden specs pass in a replicate, n={len(full)})")
    for k in keys:
        ok = [all(r[k] is not None and abs(r[k]) <= tol for r in rows if r["rep"] == rp) for rp in full]
        per = {s: np.mean([r[k] is not None and abs(r[k]) <= tol for r in by[s]]) for s in sorted(by)}
        print(f"  {k:16s} {np.mean(ok):6.1%}   per spec: " + " ".join(f"{p:.0%}" for p in per.values()))

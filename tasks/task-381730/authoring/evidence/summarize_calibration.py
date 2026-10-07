"""Summarise calibrate.py output into per-spec error quantiles and pass rates.

usage: python summarize_calibration.py calibration_runs.jsonl TOL_A TOL_RHO TOL_F
"""
import json
import sys
from collections import defaultdict

import numpy as np

rows = [json.loads(line) for line in open(sys.argv[1])]
tol = dict(maxA=float(sys.argv[2]), rho=float(sys.argv[3]), maxf=float(sys.argv[4]))
ALL = ["oracle", "fixed_effects", "session_level", "exp_kernel", "gaps_ignored", "per_session", "re_expmix", "re_gamma"]
methods = [m for m in ALL if all(m in r for r in rows)]
by = defaultdict(list)
for r in rows:
    by[r["spec"]].append(r)

print(f"replicates per spec: {min(len(v) for v in by.values())}-{max(len(v) for v in by.values())}")
print(f"tolerances: |dA|<={tol['maxA']}  |drho|<={tol['rho']}  |df|<={tol['maxf']}\n")
print("| spec | method | maxA p50 / p99 / max | rho p50 / p99 / max | maxf p50 / p99 / max | pass rate |")
print("|---|---|---|---|---|---|")
overall = {m: [] for m in methods}
for spec in sorted(by):
    for m in methods:
        e = {k: np.abs(np.array([r[m][k] for r in by[spec]])) for k in tol}   # rho is stored signed
        ok = np.all([e[k] <= tol[k] for k in tol], axis=0)
        overall[m].append(ok)
        cell = lambda k: f"{np.median(e[k]):.3f} / {np.percentile(e[k], 99):.3f} / {e[k].max():.3f}"
        print(f"| {spec} | {m} | {cell('maxA')} | {cell('rho')} | {cell('maxf')} | {ok.mean():.1%} |")
print()
hidden = [s for s in sorted(by) if s.startswith("hidden")]
idx = [sorted(by).index(s) for s in hidden]
for m in methods:
    per = np.array([overall[m][i] for i in idx])          # specs x reps
    n = min(len(x) for x in per)
    all_pass = np.all(np.stack([x[:n] for x in per]), axis=0)
    print(f"{m:13s}: P(all 6 hidden specs pass in the same replicate) = {all_pass.mean():.1%}")
print()
print("signed spectral-radius error (median over replicates) per spec:")
for spec in sorted(by):
    print(f"  {spec:17s} " + "  ".join(f"{m}={np.median([r[m]['rho'] for r in by[spec]]):+.3f}" for m in methods))

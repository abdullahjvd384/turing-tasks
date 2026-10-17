"""Summarise calibrate.py output into per-spec error quantiles and pass rates (task 390027).

usage: python summarize_calibration.py calibration_runs.jsonl TOL_A TOL_RHO TOL_F

Rows need not contain every estimator (the deep run covers oracle and fixed_effects; the other
estimators have fewer replicates). Each statistic uses the rows that contain that estimator, and
the table reports how many fits it is based on.
"""
import json
import sys
from collections import defaultdict

import numpy as np

rows = [json.loads(line) for line in open(sys.argv[1])]
tol = dict(maxA=float(sys.argv[2]), rho=float(sys.argv[3]), maxf=float(sys.argv[4]))
ALL = ["oracle", "hmm_coarse", "shared_ar1", "indep_hmm", "indep_ar1", "shared_blocks", "blocks_re15",
       "fixed_effects", "fixed_effects_60", "session_level"]
methods = [m for m in ALL if any(m in r for r in rows)]
by = defaultdict(list)
for r in rows:
    by[r["spec"]].append(r)
specs = sorted(by)
hidden = [s for s in specs if s.startswith("hidden")]


def errs(spec, m):
    rr = [r for r in by[spec] if m in r]
    return {k: np.abs(np.array([r[m][k] for r in rr])) for k in tol}, rr


print(f"tolerances: |dA|<={tol['maxA']}  |drho|<={tol['rho']}  |df|<={tol['maxf']}\n")
print("| spec | method | fits | maxA p50 / max | rho p50 / max | maxf p50 / max | dataset pass rate |")
print("|---|---|---|---|---|---|---|")
for spec in specs:
    for m in methods:
        e, rr = errs(spec, m)
        if not rr:
            continue
        ok = np.all([e[k] <= tol[k] for k in tol], axis=0)
        cell = lambda k: f"{np.median(e[k]):.3f} / {e[k].max():.3f}"
        print(f"| {spec} | {m} | {len(rr)} | {cell('maxA')} | {cell('rho')} | {cell('maxf')} | {ok.mean():.1%} |")

print("\nhidden datasets, all fits pooled:")
print("| method | fits | worst maxA | worst rho | worst maxf | dataset pass rate | P(all 6 pass, same replicate) | median signed rho range |")
print("|---|---|---|---|---|---|---|---|")
for m in methods:
    fits, worst, ok_all, meds = 0, {k: 0.0 for k in tol}, [], []
    reps_ok = defaultdict(list)
    for spec in hidden:
        e, rr = errs(spec, m)
        if not rr:
            continue
        fits += len(rr)
        for k in tol:
            worst[k] = max(worst[k], float(e[k].max()))
        ok = np.all([e[k] <= tol[k] for k in tol], axis=0)
        ok_all.extend(ok.tolist())
        for r, o in zip(rr, ok):
            reps_ok[r["rep"]].append(bool(o))
        meds.append(np.median([r[m]["rho"] for r in rr]))
    complete = [all(v) for v in reps_ok.values() if len(v) == len(hidden)]
    joint = f"{np.mean(complete):.0%} of {len(complete)}" if complete else "n/a"
    print(f"| {m} | {fits} | {worst['maxA']:.3f} | {worst['rho']:.3f} | {worst['maxf']:.3f} | "
          f"{np.mean(ok_all):.1%} | {joint} | {min(meds):+.3f} .. {max(meds):+.3f} |")

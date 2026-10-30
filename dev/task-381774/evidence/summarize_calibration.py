"""Summarise calibrate.py output: per-spec signed-error mean/sd, |error| quantiles and pass rates.

usage: python summarize_calibration.py calibration_runs.jsonl TOL_H [TOL_H ...]
"""
import json
import sys
from collections import defaultdict

import numpy as np

rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8")]
tols = [float(x) for x in sys.argv[2:]]
keys = [k for k in ["reference", "vario_15min", "vario_hourly", "quick_trial_final", "quick_trial", "fullband_block",
                    "gjr_rv5", "gjr_robust", "perday_1min", "pooled_1min", "whittle_band"] if any(k in r for r in rows)]
by = defaultdict(list)
for r in rows:
    by[r["spec"]].append(r)
print(f"replicates per spec: {min(len(v) for v in by.values())}-{max(len(v) for v in by.values())}; "
      f"estimator errors: {sum(1 for r in rows for k in r if k.endswith('_error'))}\n")

print("| spec | H | method | signed error mean +/- s.d. | abs error p50 / p99 / max | "
      + " | ".join(f"pass @ {t:g}" for t in tols) + " |")
print("|---|---|---|---|---|" + "---|" * len(tols))
for s in sorted(by):
    for k in keys:
        e = np.array([np.nan if r[k] is None else r[k] for r in by[s]], float)
        a = np.abs(e)
        rates = " | ".join(f"{np.mean(np.nan_to_num(a, nan=np.inf) <= t):.0%}" for t in tols)
        print(f"| {s} | {by[s][0]['H']} | {k} | {np.nanmean(e):+.3f} +/- {np.nanstd(e):.3f} | "
              f"{np.nanpercentile(a, 50):.3f} / {np.nanpercentile(a, 99):.3f} / {np.nanmax(a):.3f} | {rates} |")

reps = sorted({r["rep"] for r in rows})
full = [rp for rp in reps if sum(1 for r in rows if r["rep"] == rp) == len(by)]
print(f"\nP(all {len(by)} hidden specs pass in the same replicate), n = {len(full)} complete replicates\n")
print("| method | " + " | ".join(f"tol {t:g}" for t in tols) + " |")
print("|---|" + "---|" * len(tols))
for k in keys:
    cells = []
    for tol in tols:
        ok = [all(r[k] is not None and abs(r[k]) <= tol for r in rows if r["rep"] == rp) for rp in full]
        cells.append(f"{np.mean(ok):.1%}")
    print(f"| {k} | " + " | ".join(cells) + " |")

print("\nworst |error| over all hidden fits / smallest |error| on the spec where the bias shows")
for k in keys:
    worst = max(abs(r[k]) for r in rows if r[k] is not None)
    # best case of a flawed method on its most-biased spec
    spec_bias = {s: np.nanmean([abs(r[k]) for r in by[s] if r[k] is not None]) for s in by}
    s_star = max(spec_bias, key=spec_bias.get)
    best_on_star = min(abs(r[k]) for r in by[s_star] if r[k] is not None)
    print(f"  {k:16s} worst {worst:.3f}   min |err| on {s_star} {best_on_star:.3f}")

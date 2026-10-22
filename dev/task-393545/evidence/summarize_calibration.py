"""Summarise calibration_runs.jsonl (task 393545): worst errors per method, the tolerance rule, the per-fit table.

usage: python summarize_calibration.py [TOL_MEAN TOL_TW]   (prints; with tolerances also counts passes)
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
recs = [json.loads(l) for l in (HERE / "calibration_runs.jsonl").read_text().splitlines()]
MEAN = ("mean_encamped", "mean_travelling")
TW = ("tw_mean_encamped", "tw_mean_travelling")
by = defaultdict(list)
for r in recs:
    by[r["method"]].append(r)
tols = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else None


def worst(rs, keys):
    vals = [abs(r["err"][k]) for r in rs if isinstance(r["err"], dict) for k in keys]
    return max(vals) if vals else float("nan")


ok_methods = ("oracle", "comparator")
wm = max(worst(by[m], MEAN) for m in ok_methods if by[m])
wt = max(worst(by[m], TW) for m in ok_methods if by[m])
tm, tt = math.ceil(1.25 * wm * 100 - 1e-9) / 100, math.ceil(1.25 * wt * 100 - 1e-9) / 100
print(f"rule: tol = smallest multiple of 0.01 >= 1.25 x worst error of the two correct estimators")
print(f"  mean:    1.25 x {wm:.4f} = {1.25 * wm:.4f} -> {tm:.2f}")
print(f"  tw_mean: 1.25 x {wt:.4f} = {1.25 * wt:.4f} -> {tt:.2f}")
T = tols or (tm, tt)
print(f"\nwith TOL_MEAN={T[0]}, TOL_TW={T[1]}:")
print(f"{'method':24s} fits  worst mean / tw   fits within  realisations with all 6 sets within")
for m, rs in sorted(by.items()):
    good = [r for r in rs if isinstance(r["err"], dict)]
    passed = {(r["spec"], r["rep"]): all(abs(r["err"][k]) <= T[0] for k in MEAN) and all(abs(r["err"][k]) <= T[1] for k in TW)
              for r in good}
    reps = sorted({r["rep"] for r in good})
    full = sum(1 for rep in reps if sum(1 for (s, rr), v in passed.items() if rr == rep and v) == 6)
    print(f"{m:24s} {len(rs):4d}  {worst(rs, MEAN):.3f} / {worst(rs, TW):.3f}   {sum(passed.values()):3d}/{len(rs):<3d}"
          f"   {full}/{len(reps)}" + ("" if len(good) == len(rs) else f"  ({len(rs) - len(good)} errors)"))
print("\nper fit (relative errors: mean_E tw_E mean_T tw_T):")
for r in sorted(recs, key=lambda r: (r["method"], r["spec"], r["rep"])):
    e = r["err"]
    s = " ".join(f"{e[k]:+.3f}" for k in ("mean_encamped", "tw_mean_encamped", "mean_travelling", "tw_mean_travelling")) \
        if isinstance(e, dict) else e
    print(f"  {r['method']:24s} {r['spec']} rep{r['rep']} {s}  ({r['sec']} s)")

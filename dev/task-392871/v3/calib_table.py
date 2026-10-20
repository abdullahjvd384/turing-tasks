"""Calibration table of version 3 from logs/calibration_v3.jsonl (30 fits per method) at the stated tolerances.

usage: python calib_table.py logs/calibration_v3.jsonl 0.35 0.50"""
import json
import sys
from collections import defaultdict

rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8") if line.strip()]
TM, TQ = float(sys.argv[2]), float(sys.argv[3])
LABEL = {
    "ref": "reference (route- and lag-specific claim delays, check-out inspection, two portal launch days, "
           "fluid-service-time exposure, free six-day check-in and check-out profile, lognormal-mixture sieve)",
    "independent": "structurally independent correct method (written without the reference): 0.25-day histogram "
                   "latency density, a free log-intensity per day, every claim-delay pmf fitted jointly inside the "
                   "likelihood",
}
print("| Estimator | Fits | Worst median error | Worst q95 error | Claim files passed | All six passed, same replicate |")
print("|---|---|---|---|---|---|")
for m in ("ref", "independent"):
    r = [x for x in rows if x["method"] == m]
    wm = max(r, key=lambda x: abs(x["err_median"]))["err_median"]
    wq = max(r, key=lambda x: abs(x["err_q95"]))["err_q95"]
    ok = [abs(x["err_median"]) <= TM and abs(x["err_q95"]) <= TQ for x in r]
    by_rep = defaultdict(list)
    for x, o in zip(r, ok):
        by_rep[x["rep"]].append(o)
    full = [all(v) for v in by_rep.values() if len(v) == 6]
    print(f"| {LABEL[m]} | {len(r)} | {wm:+.3f} | {wq:+.3f} | {100 * sum(ok) / len(ok):.0f}% | "
          f"**{100 * sum(full) / len(full):.0f}%** ({sum(full)}/{len(full)}) |")
print()
print("Per hidden parameter set (worst absolute error over its replicates, median / q95):")
for m in ("ref", "independent"):
    for f in sorted({x["file"] for x in rows}):
        r = [x for x in rows if x["method"] == m and x["file"] == f]
        print(f"  {m:<12} {f}  n={len(r)}  median {max(abs(x['err_median']) for x in r):.3f}  "
              f"q95 {max(abs(x['err_q95']) for x in r):.3f}  mean seconds {sum(x['sec'] for x in r) / len(r):.1f}")

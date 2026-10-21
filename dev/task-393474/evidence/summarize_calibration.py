"""Summarise calibration_runs.jsonl: tolerance rule and per-method pass rates.

Rule: each tolerance is the smallest multiple of 0.01 that is at least 1.25 x the worst absolute error
of the two correct estimators (reference and structurally independent comparator) over every
realisation of the six hidden parameter sets: the calibration replicates (fresh seeds) and the shipped
hidden files themselves (reference fits, calibration_shipped.jsonl).

usage: python summarize_calibration.py [calibration_runs.jsonl] > calibration_table.md
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("calibration_runs.jsonl")
rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
shipped = path.with_name("calibration_shipped.jsonl")
if shipped.exists():
    rows += [json.loads(line) for line in shipped.read_text().splitlines() if line.strip()]
CORRECT = ("oracle", "mmpp")
worst = {k: max(abs(r[k]) for r in rows if r["method"] in CORRECT) for k in ("maxA", "rho", "maxf")}
tol = {k: math.ceil(round(1.25 * v, 6) * 100 - 1e-9) / 100 for k, v in worst.items()}
print(f"correct-estimator worst errors over {sum(r['method'] in CORRECT for r in rows)} fits "
      f"({sum(r['method'] in CORRECT and r['rep'] == 'shipped' for r in rows)} of them on the shipped hidden files): "
      f"A {worst['maxA']:.4f}, |rho| {worst['rho']:.4f}, f {worst['maxf']:.4f}")
print(f"rule (smallest multiple of 0.01 >= 1.25 x worst): TOL_A {tol['maxA']:.2f} (1.25 x {worst['maxA']:.4f} = "
      f"{1.25 * worst['maxA']:.4f}), TOL_RHO {tol['rho']:.2f} (1.25 x {worst['rho']:.4f} = {1.25 * worst['rho']:.4f}), "
      f"TOL_F {tol['maxf']:.2f} (1.25 x {worst['maxf']:.4f} = {1.25 * worst['maxf']:.4f})\n")


def ok(r):
    return r["maxA"] <= tol["maxA"] and abs(r["rho"]) <= tol["rho"] and r["maxf"] <= tol["maxf"]


by = defaultdict(list)
for r in rows:
    by[r["method"]].append(r)
print("| Estimator | Fits | Worst A / abs(rho) / f | Datasets passed | All six passed, same replicate |")
print("|---|---|---|---|---|")
for m, rs in by.items():
    reps = defaultdict(list)
    for r in rs:
        reps[r["rep"]].append(ok(r))
    joint = sum(len(v) == 6 and all(v) for v in reps.values())
    print(f"| {m} | {len(rs)} | {max(r['maxA'] for r in rs):.3f} / {max(abs(r['rho']) for r in rs):.3f} / "
          f"{max(r['maxf'] for r in rs):.3f} | {sum(map(ok, rs))}/{len(rs)} | {joint}/{len(reps)} |")
print("\nPer hidden set (worst over replicates):")
print("| Set | Estimator | Fits | Worst A / abs(rho) / f | Passed |")
print("|---|---|---|---|---|")
for s in sorted({r["spec"] for r in rows}):
    for m in by:
        rs = [r for r in rows if r["spec"] == s and r["method"] == m]
        if rs:
            print(f"| {s} | {m} | {len(rs)} | {max(r['maxA'] for r in rs):.3f} / {max(abs(r['rho']) for r in rs):.3f} / "
                  f"{max(r['maxf'] for r in rs):.3f} | {sum(map(ok, rs))}/{len(rs)} |")

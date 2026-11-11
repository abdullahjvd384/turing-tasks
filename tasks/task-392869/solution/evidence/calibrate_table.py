"""Calibration table and tolerance arithmetic (followon-print-reflexivity).

Correct methods: the reference (solution/estimate.py) on the six shipped hidden files (k = 0) and on three fresh
realisations of every hidden specification (seed + 1000 k, k = 1, 2, 3), and the two correct alternatives
(alternatives.py: alt_mmpp, alt_ar) on the shipped files and realisation k = 1. Rule (fixed before the results):
each tolerance is the smallest multiple of 0.005 that is at least 1.25 x the worst absolute error over all these fits.

usage: python calibrate_table.py <dev_dir>   (dev_dir = dev/task-392869: cal/ fits, val/ truths)
"""
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

dev = Path(sys.argv[1]).resolve()
task = dev.parents[1] / "tasks" / "task-392869"
GT = json.loads((task / "tests/data/ground_truth.json").read_text())
METHODS = {"ref": (0, 1, 2, 3), "mmpp": (0, 1), "ar": (0, 1)}
extra = [a for a in sys.argv[2:]]   # e.g. refimage fits added later: name=path_to_json_dir


def truth(k, i):
    if k == 0:
        return GT[f"hidden_{i}"]
    t = json.loads((dev / "val" / f"hidden_{i}_k{k}" / "truth.json").read_text())
    return t


def errs(r, t):
    return (float(np.abs(np.asarray(r["primary_response"]) - t["primary_response"]).max()),
            float(np.abs(np.asarray(r["followon_response"]) - t["followon_response"]).max()),
            float(r["reflexivity"] - t["reflexivity"]),
            float(np.abs(np.asarray(r["endogenous_fraction"]) - t["endogenous_fraction"]).max()))


rows = []
for m, ks in METHODS.items():
    for k in ks:
        for i in range(1, 7):
            f = dev / "cal" / f"{m}_k{k}_hidden_{i}.json"
            r = json.loads(f.read_text())
            rows.append((m, k, i) + errs(r, truth(k, i)))
for spec in extra:
    name, path = spec.split("=")
    for i in range(1, 7):
        r = json.loads((Path(path) / f"hidden_{i}.json").read_text())
        rows.append((name, 0, i) + errs(r, truth(0, i)))

print(__doc__.split("usage")[0].strip())
print()
print(f"{'method':8s} {'k':>2s} {'file':>8s} {'P max':>8s} {'F max':>8s} {'R err':>8s} {'f max':>8s}")
for m, k, i, e0, e1, er, ef in rows:
    print(f"{m:8s} {k:2d} hidden_{i} {e0:8.4f} {e1:8.4f} {er:+8.4f} {ef:8.4f}")
print()
names = ("TOL_BP", "TOL_BL", "TOL_R", "TOL_F")
for col, name in enumerate(names):
    vals = [abs(r[3 + col]) for r in rows]
    w = max(vals); at = rows[int(np.argmax(vals))]
    need = Fraction(w).limit_denominator(10 ** 9) * Fraction(5, 4)
    tol = Fraction(math.ceil(need / Fraction(1, 200)), 200)
    print(f"{name}: worst {w:.4f} ({at[0]} k{at[1]} hidden_{at[2]}); 1.25 x {w:.4f} = {float(need):.4f} -> {float(tol):.3f}")
print(f"\n{len(rows)} fits; per method worst (P / F / |R| / f):")
for m in sorted({r[0] for r in rows}):
    sub = [r for r in rows if r[0] == m]
    print(f"  {m:8s} " + " / ".join(f"{max(abs(r[3 + c]) for r in sub):.4f}" for c in range(4)) + f"  ({len(sub)} fits)")

dev_truth = dev / "dev_truth.json"
if dev_truth.exists():
    dt = json.loads(dev_truth.read_text())
    print()
    print("reference on the development files (not part of the rule):")
    for i in (1, 2, 3):
        f = dev / "cal" / f"ref_dev_{i}.json"
        if f.exists():
            e = errs(json.loads(f.read_text()), dt[f"dataset_{i}"])
            print(f"  dataset_{i}: P {e[0]:.4f}  F {e[1]:.4f}  R {e[2]:+.4f}  f {e[3]:.4f}")

"""Tolerance calibration table for task 394683.

Correct methods: the reference (solution/estimate.py) on the six shipped hidden files and on one fresh realisation
of each hidden specification (seed + 1000); the structurally independent comparator (solution/evidence/
mmpp_comparator.py) and the AR-level alternative (ar_level_variant.py) on the six shipped files. Rule: each
tolerance is the smallest multiple of 0.005 that is at least 1.25 x the worst absolute error over all these fits.
usage: python calibrate_table.py > ../../../tasks/task-394683/solution/evidence/calibration_table.txt
"""
import json
import math
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    p = HERE / name
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


CORRECT = ("ref", "independent", "ar_level")
fits = {}
for r in load("main.jsonl") + load("b.jsonl"):
    if r["rc"] == 0 and r["label"] in CORRECT and "/h" in r["data"].replace("\\", "/"):
        fits[(r["label"], r["data"])] = r
rows = sorted(fits.items(), key=lambda kv: (CORRECT.index(kv[0][0]), kv[0][1]))
print("method       | data (bench3/h<spec>_k<offset>; k0 = shipped hidden file) | secs  | max|dA| | |drho|  | max|df|")
worst = {"A": Fraction(0), "rho": Fraction(0), "f": Fraction(0)}
arg = {}
for (m, d), r in rows:
    vals = {"A": abs(r["maxA"]), "rho": abs(r["drho"]), "f": abs(r["maxf"])}
    for k, v in vals.items():
        if Fraction(str(v)) > worst[k]:
            worst[k] = Fraction(str(v)); arg[k] = f"{m} {d}"
    print(f"{m:12s} | {d:16s} | {r['secs']:5.0f} | {vals['A']:.4f}  | {vals['rho']:.4f} | {vals['f']:.4f}")

print("\nfits: " + ", ".join(f"{m} {sum(1 for (k, _) in fits if k == m)}" for m in CORRECT) + f", total {len(fits)}")
step = Fraction(1, 200)
for k, name in (("A", "TOL_A (each matrix entry)"), ("rho", "TOL_RHO (spectral radius)"), ("f", "TOL_F (each endogenous fraction)")):
    need = Fraction(5, 4) * worst[k]
    tol = math.ceil(need / step) * step
    print(f"{name}: 1.25 x {float(worst[k]):.4f} ({arg[k]}) = {float(need):.5f} -> {float(tol):.3f}")

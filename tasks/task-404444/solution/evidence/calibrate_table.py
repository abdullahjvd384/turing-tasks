"""Tolerance calibration table for task 404444.

Correct methods: the reference (solution/estimate.py), the structurally independent comparator (solution/evidence/
mmpp_comparator.py) and the approximation-free variant (exact_variant.py), each on the six shipped hidden files and
on one fresh realisation of each hidden specification (seed + 1000). The log-AR(1)-level variant
(ar_level_variant.py, graded as the third correct alternative) is listed below the table: on #393534's 41-point grid
(label `ar`, 12 fits) it was biased up by grid coarseness; on the 81-point grid it now uses (labels `arfine`, `ar81`)
it ran on the six shipped files after the calibration and is not part of the rule. Rule: each
tolerance is the smallest multiple of 0.005 that is at least 1.25 x the worst absolute error over all these fits.
usage: python calibrate_table.py > ../../../tasks/task-404444/solution/evidence/calibration_table.txt
"""
import json
import math
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    p = HERE / name
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


CORRECT = ("ref", "comp", "exact")
fits = {}
for r in load("main.jsonl") + load("b.jsonl"):
    if r["rc"] == 0 and r["label"] in CORRECT and "cal/hidden_" in r["data"].replace("\\", "/"):
        fits[(r["label"], r["data"])] = r
rows = sorted(fits.items(), key=lambda kv: (CORRECT.index(kv[0][0]), kv[0][1]))
print("method       | data (cal/hidden_<spec>_k<offset>; k0 = shipped hidden file) | secs  | max|dA| | |drho|  | max|df|")
worst = {"A": Fraction(0), "rho": Fraction(0), "f": Fraction(0)}
arg = {}
for (m, d), r in rows:
    vals = {"A": abs(r["maxA"]), "rho": abs(r["drho"]), "f": abs(r["maxf"])}
    for k, v in vals.items():
        if Fraction(str(v)) > worst[k]:
            worst[k] = Fraction(str(v)); arg[k] = f"{m} {d}"
    print(f"{m:12s} | {d:20s} | {r['secs']:5.0f} | {vals['A']:.4f}  | {vals['rho']:.4f} | {vals['f']:.4f}")

print("\nfits: " + ", ".join(f"{m} {sum(1 for (k, _) in fits if k == m)}" for m in CORRECT) + f", total {len(fits)}")
step = Fraction(1, 200)
for k, name in (("A", "TOL_A (each matrix entry)"), ("rho", "TOL_RHO (spectral radius)"), ("f", "TOL_F (each response fraction)")):
    need = Fraction(5, 4) * worst[k]
    tol = math.ceil(need / step) * step
    print(f"{name}: 1.25 x {float(worst[k]):.4f} ({arg[k]}) = {float(need):.5f} -> {float(tol):.3f}")

print()
print("not calibration members: log-AR(1)-level variant (ar_level_variant.py); ar = 41-point grid (superseded),")
print("arfine / ar81 = 81-point grid (the shipped variant), shipped hidden files only")
for f in ("main.jsonl", "arfine.jsonl", "ar81.jsonl"):
    for r in sorted((r for r in load(f) if r["rc"] == 0 and r["label"] in ("ar", "arfine", "ar81")), key=lambda r: r["data"]):
        print(f"{r['label']:12s} | {r['data']:20s} | {r['secs']:5.0f} | {abs(r['maxA']):.4f}  | {r['drho']:+.4f} | {abs(r['maxf']):.4f}")

"""Tolerance calibration table for task 393492.

Correct methods: the reference (solution/estimate.py) on the six shipped hidden files and on three fresh
realisations of each hidden specification (seed + 1000 k, k = 1, 2, 3); the structurally independent comparator
(solution/evidence/mmpp_comparator.py), the AR-level alternative (ar_level_variant.py) and the reference without
its approximations (exact_variant.py), each on the shipped files and the k = 1 realisations. Rule: each tolerance
is the smallest multiple of 0.005 that is at least 1.25 x the worst absolute error over all these fits.
usage: python calibrate_table.py > ../../../tasks/task-393492/solution/evidence/calibration_table.txt
"""
import json
import math
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    p = HERE / name
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


main, b, c = load("main.jsonl"), load("b.jsonl"), load("c.jsonl")
# k = 1 reference fits: val.jsonl (pre-shipping spec validation), except hidden_3, whose burst law was changed
# after that run; its k = 1 fit under the shipped specification is in val2.jsonl (val/hidden_dataset_3_v2_k1,
# byte-identical to val/hidden_dataset_3_k1 as regenerated)
val = [r for r in load("val.jsonl") if "hidden_dataset_3" not in r["data"]] + \
      [dict(r, data="val/hidden_dataset_3_k1") for r in load("val2.jsonl") if r["label"] == "ref"]
CORRECT = ("ref", "independent", "ar_level", "exact_variant")
fits = {}
for r in val:                                            # reference, k = 1 (hidden specs)
    if r["rc"] == 0 and r["label"] == "ref" and "hidden_dataset" in r["data"]:
        fits[("ref", r["data"])] = r
for r in main:
    if r["rc"] == 0 and r["label"] in CORRECT and "hidden" in r["data"]:
        fits[(r["label"], r["data"])] = r
for r in b + c:
    if r["rc"] == 0 and r["label"] in CORRECT and "edge" not in r["data"]:
        fits[(r["label"], r["data"])] = r
rows = sorted(fits.items(), key=lambda kv: (kv[0][0], kv[0][1]))
print("method       | data                          | secs  | max|dA| | |drho|  | max|df|")
worst = {"A": Fraction(0), "rho": Fraction(0), "f": Fraction(0)}
arg = {}
for (m, d), r in rows:
    vals = {"A": abs(r["maxA"]), "rho": abs(r["drho"]), "f": abs(r["maxf"])}
    for k, v in vals.items():
        if Fraction(str(v)) > worst[k]:
            worst[k] = Fraction(str(v)); arg[k] = f"{m} {d}"
    print(f"{m:12s} | {d:29s} | {r['secs']:5.0f} | {vals['A']:.4f}  | {vals['rho']:.4f} | {vals['f']:.4f}")

print("\nfits: " + ", ".join(f"{m} {sum(1 for (k, _) in fits if k == m)}" for m in CORRECT) + f", total {len(fits)}")
step = Fraction(1, 200)
for k, name in (("A", "TOL_A (each matrix entry)"), ("rho", "TOL_RHO (spectral radius)"), ("f", "TOL_F (each endogenous fraction)")):
    need = Fraction(5, 4) * worst[k]
    tol = math.ceil(need / step) * step
    print(f"{name}: 1.25 x {float(worst[k]):.4f} ({arg[k]}) = {float(need):.5f} -> {float(tol):.3f}")

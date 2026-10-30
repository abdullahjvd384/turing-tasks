"""Tolerance calibration table for task 393534.

Correct methods: the reference (solution/estimate.py) on the six shipped hidden files and on three fresh
realisations of each hidden specification (seed + 1000 k, k = 1, 2, 3); the structurally independent comparator
(solution/evidence/mmpp_comparator.py), the AR-level alternative (ar_level_variant.py) and the reference without
its approximations (exact_variant.py), each on the shipped files and the k = 1 realisations. Rule: each tolerance
is the smallest multiple of 0.005 that is at least 1.25 x the worst absolute error over all these fits.
Comparator results in main.jsonl (earlier comparator versions) are superseded and not used.
usage: python calibrate_table.py > ../../../tasks/task-393534/solution/evidence/calibration_table.txt
"""
import json
import math
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    p = HERE / name
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


main, b, c, val = load("main.jsonl"), load("b.jsonl"), load("c.jsonl"), load("val_ref.jsonl")
CORRECT = ("ref", "independent", "ar_level", "exact_variant")
fits = {}
for r in val:                                            # reference, k = 1 (hidden specs)
    if r["rc"] == 0 and "hidden_dataset" in r["data"]:
        fits[("ref", r["data"])] = r
for r in main:                                           # reference only: main's comparator runs are superseded
    if r["rc"] == 0 and r["label"] == "ref" and "hidden" in r["data"]:
        fits[("ref", r["data"])] = r
for r in b + c:
    if r["rc"] == 0 and r["label"] in CORRECT:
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
n_ref = sum(1 for (m, _) in fits if m == "ref"); n_ind = sum(1 for (m, _) in fits if m == "independent")
print(f"\nfits: reference {n_ref}, independent comparator {n_ind}")
step = Fraction(1, 200)
for k, name in (("A", "TOL_A (each matrix entry)"), ("rho", "TOL_RHO (spectral radius)"), ("f", "TOL_F (each propagated fraction)")):
    need = Fraction(5, 4) * worst[k]
    tol = math.ceil(need / step) * step
    print(f"{name}: 1.25 x {float(worst[k]):.4f} ({arg[k]}) = {float(need):.5f} -> {float(tol):.3f}")

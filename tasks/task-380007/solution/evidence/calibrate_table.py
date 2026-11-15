"""Calibration table and tolerance arithmetic (informed-trade-reflexivity, #380007).

Correct methods: the reference (solution/estimate.py) and the two correct alternatives (alternatives.py --level ar /
mmpp) on the six shipped hidden files (k = 0) and on fresh realisations of every hidden specification
(generate_data.py --only hidden/dataset_<h> --seed-offset k, seed + 1000 k), every fit of the laptop calibration
that exists (cal/out/{ref,alt_ar,alt_mmpp}_hidden_<h>_k<k>.json against cal/data/hidden_<h>_k<k>/truth.json).
Rule (fixed before the results): each tolerance is the smallest multiple of 0.005 that is at least 1.25 x the worst
absolute error over all these fits, for the four checked quantities: every response-matrix entry (TOL_A), the
damping (TOL_K), the spectral radius of damping x response matrix (TOL_RHO) and every endogenous fraction (TOL_F).

usage: python calibrate_table.py [dev_dir] > calibration_table.txt   (dev_dir default dev/task-380007)
"""
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
dev = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else TASK.parents[1] / "dev" / "task-380007"
METHODS = ("ref", "alt_ar", "alt_mmpp")
NAMES = ("TOL_A", "TOL_K", "TOL_RHO", "TOL_F")
GT = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())


def rho(A):
    return float(np.max(np.abs(np.linalg.eigvals(np.asarray(A, float)))))


def errs(r, t):
    A = np.asarray(r["response_matrix"], float); k = float(r["damping"])
    return (float(np.abs(A - np.asarray(t["response_matrix"])).max()),
            k - float(t["damping"]),
            rho(k * A) - float(t["feedback_radius"]),
            float(np.abs(np.asarray(r["endogenous_fraction"]) - t["endogenous_fraction"]).max()))


rows = []
for m in METHODS:
    for f in sorted((dev / "cal" / "out").glob(f"{m}_hidden_*_k*.json")):
        if f.name.count(".") != 1:                            # skip .diag.json / .noinherit.json
            continue
        h, k = (int(x) for x in f.stem[len(m) + len("_hidden_"):].split("_k"))
        t = json.loads((dev / "cal" / "data" / f"hidden_{h}_k{k}" / "truth.json").read_text())
        if k == 0:                                            # the shipped file: its truth is the graded one
            assert np.allclose(t["response_matrix"], GT[f"hidden_{h}"]["response_matrix"]) and \
                t["n_trades"] == GT[f"hidden_{h}"]["n_trades"], f"staged hidden_{h}_k0 is not the shipped file"
        rows.append((m, k, h) + errs(json.loads(f.read_text()), t))

print(__doc__.split("usage")[0].strip())
print()
print(f"{'method':8s} {'k':>2s} {'file':>8s} {'A max':>8s} {'k err':>8s} {'rhoN err':>8s} {'f max':>8s}")
for m, k, h, eA, ek, er, ef in sorted(rows, key=lambda r: (METHODS.index(r[0]), r[1], r[2])):
    print(f"{m:8s} {k:2d} hidden_{h} {eA:8.4f} {ek:+8.4f} {er:+8.4f} {ef:8.4f}")
print()
if not rows:
    sys.exit("no fits found")
for col, name in enumerate(NAMES):
    vals = [abs(r[3 + col]) for r in rows]
    w = max(vals); at = rows[int(np.argmax(vals))]
    need = Fraction(w).limit_denominator(10 ** 9) * Fraction(5, 4)
    tol = Fraction(math.ceil(need / Fraction(1, 200)), 200)
    print(f"{name}: worst {w:.4f} ({at[0]} k{at[1]} hidden_{at[2]}); 1.25 x {w:.4f} = {float(need):.4f} -> {float(tol):.3f}")
print(f"\n{len(rows)} fits; per method worst (A / |kappa| / |rhoN| / f):")
for m in METHODS:
    sub = [r for r in rows if r[0] == m]
    if sub:
        print(f"  {m:8s} " + " / ".join(f"{max(abs(r[3 + c]) for r in sub):.4f}" for c in range(4))
              + f"  ({len(sub)} fits, k = {sorted({r[1] for r in sub})})")
missing = [(m, h) for m in METHODS for h in range(1, 7) if not (dev / "cal" / "out" / f"{m}_hidden_{h}_k0.json").exists()]
if missing:
    print("WARNING: missing shipped-file fits:", missing)

dev_truth = dev / "dev_truth.json"
if dev_truth.exists():
    dt = json.loads(dev_truth.read_text())
    print()
    print("reference on the development files (not part of the rule):")
    for i in (1, 2, 3):
        f = dev / "cal" / "out" / f"ref_dev_{i}.json"
        if f.exists():
            e = errs(json.loads(f.read_text()), dt[f"dataset_{i}"])
            print(f"  dataset_{i}: A {e[0]:.4f}  kappa {e[1]:+.4f}  rhoN {e[2]:+.4f}  f {e[3]:.4f}")

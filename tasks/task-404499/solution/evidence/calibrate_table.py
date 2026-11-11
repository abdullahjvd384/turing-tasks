"""Calibration table and tolerance arithmetic (patient-order-reflexivity, #404499).

Correct methods: the reference (solution/estimate.py) and the two correct alternatives (alternatives.py, variants a /
and b) on the six shipped hidden files (k = 0) and on fresh realisations of every hidden specification
(generate_data.py --only hidden/dataset_<h> --seed-offset k, seed + 1000 k), every fit of the laptop calibration
that exists (cal/out/{ref,alt_a,alt_b}_hidden_<h>_k<k>.json against cal/data/hidden_<h>_k<k>/truth.json), and the
reference on four realisations of each class-edge specification (edge_specs.py; cal/out/ref_edge_<e>_k<k>.json): the
tolerances must cover correct-method variation over the whole stated class (v1.0.1, after the Auto Review
Threshold-rationale FAIL of v1.0.0, whose rule used the hidden-specification fits only).
Rule: each tolerance is the smallest multiple of 0.005 (0.0025 for TOL_R) that is at least 1.25 x the worst
absolute error over all these fits, for the four checked quantities: every branching-matrix entry (TOL_A), the
spectral radius of the submitted matrix (TOL_RHO), every endogenous fraction (TOL_F) and every released
fraction (TOL_R).

usage: python calibrate_table.py [dev_dir] > calibration_table.txt   (dev_dir default dev/task-404499)
"""
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
dev = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else TASK.parents[1] / "dev" / "task-404499"
METHODS = ("ref", "alt_a", "alt_b")
NAMES = ("TOL_A", "TOL_RHO", "TOL_F", "TOL_R")
GT = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())


def rho(A):
    return float(np.max(np.abs(np.linalg.eigvals(np.asarray(A, float)))))


def errs(r, t):
    A = np.asarray(r["branching_matrix"], float)
    return (float(np.abs(A - np.asarray(t["branching_matrix"])).max()),
            rho(A) - float(t["spectral_radius"]),
            float(np.abs(np.asarray(r["endogenous_fraction"]) - t["endogenous_fraction"]).max()),
            float(np.abs(np.asarray(r["released_fraction"]) - t["released_fraction"]).max()))


rows = []
for m in METHODS:
    for f in sorted((dev / "cal" / "out").glob(f"{m}_hidden_*_k*.json")):
        if f.name.count(".") != 1:                            # skip .diag.json / .noinherit.json
            continue
        h, k = (int(x) for x in f.stem[len(m) + len("_hidden_"):].split("_k"))
        t = json.loads((dev / "cal" / "data" / f"hidden_{h}_k{k}" / "truth.json").read_text())
        if k == 0:                                            # the shipped file: its truth is the graded one
            assert np.allclose(t["branching_matrix"], GT[f"hidden_{h}"]["branching_matrix"]) and \
                t["n_trades"] == GT[f"hidden_{h}"]["n_trades"], f"staged hidden_{h}_k0 is not the shipped file"
        rows.append((m, k, f"hidden_{h}") + errs(json.loads(f.read_text()), t))
for f in sorted((dev / "cal" / "out").glob("ref_edge_*_k*.json")):
    if f.name.count(".") != 1:
        continue
    e, k = f.stem[len("ref_"):].rsplit("_k", 1)
    t = json.loads((dev / "cal" / "data" / f"{e}_k{k}" / "truth.json").read_text())
    rows.append(("ref", int(k), e) + errs(json.loads(f.read_text()), t))

print(__doc__.split("usage")[0].strip())
print()
print(f"{'method':8s} {'k':>2s} {'file':>8s} {'A max':>8s} {'rho err':>8s} {'f max':>8s} {'r max':>8s}")
for m, k, h, eA, er, ef, ea in sorted(rows, key=lambda r: (METHODS.index(r[0]), r[1], r[2])):
    print(f"{m:8s} {k:2d} {h:>8s} {eA:8.4f} {er:+8.4f} {ef:8.4f} {ea:8.4f}")
print()
if not rows:
    sys.exit("no fits found")
for col, name in enumerate(NAMES):
    vals = [abs(r[3 + col]) for r in rows]
    w = max(vals); at = rows[int(np.argmax(vals))]
    need = Fraction(w).limit_denominator(10 ** 9) * Fraction(5, 4)
    grid = 400 if name == "TOL_R" else 200
    tol = Fraction(math.ceil(need / Fraction(1, grid)), grid)
    print(f"{name}: worst {w:.4f} ({at[0]} k{at[1]} {at[2]}); 1.25 x {w:.4f} = {float(need):.4f} -> {float(tol):.4f}")
print(f"\n{len(rows)} fits; per method worst (A / |rho| / f / r):")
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
            print(f"  dataset_{i}: A {e[0]:.4f}  rho {e[1]:+.4f}  f {e[2]:.4f}  a {e[3]:.4f}")

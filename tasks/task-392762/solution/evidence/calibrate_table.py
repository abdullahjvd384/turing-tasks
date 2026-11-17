"""Calibration table and tolerance arithmetic (anticipated-block-reflexivity, #392762).

Correct methods over the whole stated class: the reference (solution/estimate.py) and the two correct alternatives
(alternatives.py --level ar / mmpp) on the six shipped hidden files (k = 0), on fresh realisations of every hidden
specification (generate_data.py --only hidden/dataset_<h> --seed-offset k, seed + 1000 k) and on realisations of the
three class-edge specifications of edge_specs.py (seed + 1000 k; the reference k = 0-3, the alternatives k = 0-1):
every fit of the laptop calibration that exists (cal/out/{ref,alt_ar,alt_mmpp}_<file>_k<k>.json against
cal/data/<file>_k<k>/truth.json).
Rule (fixed before the class-edge fits of the alternatives and of the reference at k = 2, 3 were run): each tolerance
is the smallest multiple of 0.005 that is at least 1.25 x the worst absolute error over all these fits, hidden
specifications and class edges together, for the four checked quantities: every branching-matrix entry (TOL_A), the
spectral radius of the submitted matrix (TOL_RHO), every endogenous fraction (TOL_F) and every anticipatory fraction
(TOL_AF). Bounds taken from the hidden specifications alone would not cover datasets the instruction admits.

usage: python calibrate_table.py [dev_dir] > calibration_table.txt   (dev_dir default dev/task-392762)
"""
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
dev = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else TASK.parents[1] / "dev" / "task-392762"
METHODS = ("ref", "alt_ar", "alt_mmpp")
NAMES = ("TOL_A", "TOL_RHO", "TOL_F", "TOL_AF")
GT = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())


def rho(A):
    return float(np.max(np.abs(np.linalg.eigvals(np.asarray(A, float)))))


def errs(r, t):
    A = np.asarray(r["branching_matrix"], float)
    return (float(np.abs(A - np.asarray(t["branching_matrix"])).max()),
            rho(A) - float(t["spectral_radius"]),
            float(np.abs(np.asarray(r["endogenous_fraction"]) - t["endogenous_fraction"]).max()),
            float(np.abs(np.asarray(r["anticipatory_fraction"]) - t["anticipatory_fraction"]).max()))


rows = []
for m in METHODS:
    for kind in ("hidden", "edge"):
        for f in sorted((dev / "cal" / "out").glob(f"{m}_{kind}_*_k*.json")):
            if f.name.count(".") != 1:                        # skip .diag.json / .noinherit.json
                continue
            h, k = f.stem[len(m) + 1:].rsplit("_k", 1)
            k = int(k)
            t = json.loads((dev / "cal" / "data" / f"{h}_k{k}" / "truth.json").read_text())
            if kind == "hidden" and k == 0:                   # the shipped file: its truth is the graded one
                assert np.allclose(t["branching_matrix"], GT[h]["branching_matrix"]) and \
                    t["n_trades"] == GT[h]["n_trades"], f"staged {h}_k0 is not the shipped file"
            rows.append((m, k, h) + errs(json.loads(f.read_text()), t))

print(__doc__.split("usage")[0].strip())
print()
print(f"{'method':8s} {'k':>2s} {'file':>8s} {'A max':>8s} {'rho err':>8s} {'f max':>8s} {'a max':>8s}")
for m, k, h, eA, er, ef, ea in sorted(rows, key=lambda r: (METHODS.index(r[0]), r[2].startswith("edge"), r[1], r[2])):
    print(f"{m:8s} {k:2d} {h:>8s} {eA:8.4f} {er:+8.4f} {ef:8.4f} {ea:8.4f}")
print()
if not rows:
    sys.exit("no fits found")
for col, name in enumerate(NAMES):
    vals = [abs(r[3 + col]) for r in rows]
    w = max(vals); at = rows[int(np.argmax(vals))]
    need = Fraction(w).limit_denominator(10 ** 9) * Fraction(5, 4)
    tol = Fraction(math.ceil(need / Fraction(1, 200)), 200)
    hid = max(abs(r[3 + col]) for r in rows if r[2].startswith("hidden"))
    print(f"{name}: worst {w:.4f} ({at[0]} k{at[1]} {at[2]}); 1.25 x {w:.4f} = {float(need):.4f} -> {float(tol):.3f}"
          f"   (hidden specifications alone: worst {hid:.4f})")
print(f"\n{len(rows)} fits; per method worst (A / |rho| / f / a):")
for m in METHODS:
    for kind in ("hidden", "edge"):
        sub = [r for r in rows if r[0] == m and r[2].startswith(kind)]
        if sub:
            print(f"  {m:8s} {kind:6s} " + " / ".join(f"{max(abs(r[3 + c]) for r in sub):.4f}" for c in range(4))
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

"""Calibration table and tolerance arithmetic (remediation-audit-cascades, #381775 v1.1.0).

Correct methods over the whole stated class: the reference (solution/estimate.py, `ref`), the two correct
alternatives (grid_comparator.py `grid`, ou_level.py `ou`) and the sensitivity check (fine_variant.py `fine`) on the
six shipped hidden files (k = 0), on fresh
realisations of every hidden specification (generate_data.py --only hidden/dataset_<h> --seed-offset k, seed +
1000 k; the reference k = 1, 2, the alternatives k = 1) and on realisations of the two class-edge specifications of
edge_specs.py (seed + 1000 k; the reference k = 0-3, the alternatives k = 0-1): every fit that exists
(v2/out/<method>_h<h>_k<k>.json and <method>_edge<e>_k<k>.json, 2-CPU agent-image containers; the fit is
deterministic and does not depend on the thread count).
Rule (fixed before any fit on the shipped seeds): each tolerance is the smallest multiple of 0.005 that is at least
1.25 x the worst absolute error over all these fits, hidden specifications and class edges together, for the three
checked quantities: every cascade-matrix entry (TOL_A), the spectral radius of the submitted matrix (TOL_RHO) and
every caused fraction (TOL_F). Bounds taken from the hidden specifications alone would not cover datasets the
instruction admits.

usage: python calibrate_table.py [dev_v2_dir] > calibration_table.txt   (default dev/task-381775/v2)
"""
import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
dev = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else TASK.parents[1] / "dev" / "task-381775" / "v2"
METHODS = ("ref", "grid", "ou", "fine")
NAMES = ("TOL_A", "TOL_RHO", "TOL_F")
GT = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())


def rho(A):
    return float(np.max(np.abs(np.linalg.eigvals(np.asarray(A, float)))))


def truth_of(name, k):
    """(A, rho, fractions) of hidden file h or edge e at realisation k."""
    if name.startswith("h"):
        t = json.loads((dev / "cal" / f"k{k}" / f"hidden_dataset_{name[1:]}_truth.json").read_text())[f"dataset_{name[1:]}"]
        out = (t["A"], t["rho"], t["fraction"])
        if k == 0:                                            # the shipped file: its truth is the graded one
            g = GT[f"hidden_{name[1:]}"]
            assert np.allclose(out[0], g["cascade_matrix"]) and np.allclose(out[2], g["caused_fraction"]), name
        return out
    t = json.loads((dev / "cal" / "edge" / f"edge_truth_k{k}.json").read_text())[f"k{k}_edge_{name[4:]}"]
    return t["cascade_matrix"], t["spectral_radius"], t["caused_fraction"]


def errs(r, t):
    A = np.asarray(r["cascade_matrix"], float)
    return (float(np.abs(A - np.asarray(t[0])).max()), rho(A) - float(t[1]),
            float(np.abs(np.asarray(r["caused_fraction"]) - np.asarray(t[2])).max()))


rows = []
for m in METHODS:
    for f in sorted((dev / "out").glob(f"{m}_*_k*.json")):
        mm = re.fullmatch(rf"{m}_((?:h\d)|(?:edge\d))_k(\d)\.json", f.name)
        if mm is None:
            continue
        name, k = mm.group(1), int(mm.group(2))
        rows.append((m, k, name) + errs(json.loads(f.read_text()), truth_of(name, k)))

print(__doc__.split("usage")[0].strip())
print()
print(f"{'method':7s} {'k':>2s} {'file':>6s} {'A max':>8s} {'rho err':>8s} {'f max':>8s}")
for m, k, h, eA, er, ef in sorted(rows, key=lambda r: (METHODS.index(r[0]), r[2].startswith("edge"), r[1], r[2])):
    print(f"{m:7s} {k:2d} {h:>6s} {eA:8.4f} {er:+8.4f} {ef:8.4f}")
print()
if not rows:
    sys.exit("no fits found")
for col, name in enumerate(NAMES):
    vals = [abs(r[3 + col]) for r in rows]
    w = max(vals); at = rows[int(np.argmax(vals))]
    need = Fraction(w).limit_denominator(10 ** 9) * Fraction(5, 4)
    tol = Fraction(math.ceil(need / Fraction(1, 200)), 200)
    hid = max(abs(r[3 + col]) for r in rows if r[2].startswith("h"))
    print(f"{name}: worst {w:.4f} ({at[0]} k{at[1]} {at[2]}); 1.25 x {w:.4f} = {float(need):.4f} -> {float(tol):.3f}"
          f"   (hidden specifications alone: worst {hid:.4f})")
print(f"\n{len(rows)} fits; per method worst (A / |rho| / f):")
for m in METHODS:
    for kind in ("h", "edge"):
        sub = [r for r in rows if r[0] == m and (r[2].startswith(kind) if kind == "edge" else r[2][0] == "h")]
        if sub:
            print(f"  {m:5s} {'hidden' if kind == 'h' else 'edge':6s} "
                  + " / ".join(f"{max(abs(r[3 + c]) for r in sub):.4f}" for c in range(3))
                  + f"  ({len(sub)} fits, k = {sorted({r[1] for r in sub})})")
missing = [(m, h) for m in METHODS for h in range(1, 7) if not (dev / "out" / f"{m}_h{h}_k0.json").exists()]
if missing:
    print("WARNING: missing shipped-file fits:", missing)
dt_path = dev / "dev_truth.json"
if dt_path.exists():
    dt = json.loads(dt_path.read_text())
    print("\nreference on the development files (not part of the rule):")
    for i in (1, 2, 3):
        f = dev / "out" / f"ref_dev{i}.json"
        if f.exists():
            t = dt[f"dataset_{i}"]
            e = errs(json.loads(f.read_text()), (t["A"], t["rho"], t["fraction"]))
            print(f"  dataset_{i}: A {e[0]:.4f}  rho {e[1]:+.4f}  f {e[2]:.4f}")

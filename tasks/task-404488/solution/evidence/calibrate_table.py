"""Calibration table and tolerance arithmetic (superseded-reaction-reflexivity, #404488).

Correct methods: the reference (solution/estimate.py) and the two correct alternatives (alternatives.py, variants a
and b). Fits: the reference on the six shipped hidden files and on three fresh realisations of every hidden
specification (generate_data.py --only hidden/dataset_<h> --seed-offset K, seed + 1000 K, K = 1, 2, 3); alt_a and
alt_b on the six shipped hidden files and on the first fresh realisation (K = 1). Every fit that exists is used:
fits/{ref,alt_a,alt_b}/hidden_<h>.json against tests/data/ground_truth.json, fits/<method>/hidden_<h>_o<K>.json
against cal/hidden_<h>_o<K>/truth.json (dev/task-404488); and the reference on three realisations of each class-edge
specification (edge_specs.py: fits/ref/edge_<e>_k<K>.json against edge/edge_<e>_k<K>/truth.json).
Rule: each tolerance is the smallest multiple of 0.005 that is at least 1.25 x the worst absolute error over all
these fits, for the four checked quantities: every branching-matrix entry (TOL_A), the spectral radius of the
submitted matrix (TOL_RHO), every endogenous fraction (TOL_F) and every abandoned share (TOL_Q). The arithmetic is
exact (fractions): worst error w as a fraction, 5/4 w, rounded up to the 1/200 grid.

usage: python calibrate_table.py [dev_dir] > calibration_table.txt   (dev_dir default dev/task-404488)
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
dev = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else TASK.parents[1] / "dev" / "task-404488"
FITS = dev / "fits"
METHODS = ("ref", "alt_a", "alt_b")
OFFSETS = {"ref": (1, 2, 3), "alt_a": (1,), "alt_b": (1,)}
NAMES = ("TOL_A", "TOL_RHO", "TOL_F", "TOL_Q")
GRID = 200                                                    # multiples of 0.005
GT = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
SRC = (TASK / "tests" / "test_state.py").read_text(encoding="utf-8")
INSTR = (TASK / "instruction.md").read_text(encoding="utf-8")


def rho(A):
    return float(np.max(np.abs(np.linalg.eigvals(np.asarray(A, float)))))


def errs(r, t):
    A = np.asarray(r["branching_matrix"], float)
    return (float(np.abs(A - np.asarray(t["branching_matrix"])).max()),
            rho(A) - float(t["spectral_radius"]),
            float(np.abs(np.asarray(r["endogenous_fraction"]) - t["endogenous_fraction"]).max()),
            float(np.abs(np.asarray(r["abandoned_share"]) - t["abandoned_share"]).max()))


rows, missing = [], []
for m in METHODS:
    for h in range(1, 7):
        for k in (0,) + OFFSETS[m]:
            f = FITS / m / (f"hidden_{h}.json" if k == 0 else f"hidden_{h}_o{k}.json")
            if not f.exists():
                missing.append(f.relative_to(dev).as_posix())
                continue
            if k == 0:                                        # the shipped file: its truth is the graded one
                t = GT[f"hidden_{h}"]
            else:
                t = json.loads((dev / "cal" / f"hidden_{h}_o{k}" / "truth.json").read_text())
                assert t["seed"] == GT[f"hidden_{h}"]["seed"] and t["seed_offset"] == k, \
                    f"cal/hidden_{h}_o{k} is not hidden_{h} with seed offset {k}"
            rows.append((m, k, f"hidden_{h}") + errs(json.loads(f.read_text()), t))
# class-edge specifications (edge_specs.py): the reference on every realisation, truth from the simulation
for e in ("edge_1", "edge_2"):
    for k in range(3):
        f = FITS / "ref" / f"{e}_k{k}.json"
        if not f.exists():
            missing.append(f.relative_to(dev).as_posix())
            continue
        t = json.loads((dev / "edge" / f"{e}_k{k}" / "truth.json").read_text())
        rows.append(("ref", k, e) + errs(json.loads(f.read_text()), t))

print(__doc__.split("usage")[0].strip())
print()
print("k = 0: the shipped hidden file; k >= 1: fresh realisation with seed + 1000 k")
print(f"{'method':8s} {'k':>2s} {'file':>8s} {'A max':>8s} {'rho err':>8s} {'f max':>8s} {'q max':>8s}")
for m, k, h, eA, er, ef, eq in sorted(rows, key=lambda r: (METHODS.index(r[0]), r[1], r[2])):
    print(f"{m:8s} {k:2d} {h:>9s} {eA:8.4f} {er:+8.4f} {ef:8.4f} {eq:8.4f}")
print()
if not rows:
    sys.exit("no fits found")
for col, name in enumerate(NAMES):
    vals = [abs(r[3 + col]) for r in rows]
    w = max(vals); at = rows[int(np.argmax(vals))]
    wf = Fraction(w)                                          # the exact binary value of the worst error
    need = wf * Fraction(5, 4)
    tol = Fraction(math.ceil(need * GRID), GRID)
    print(f"{name}: worst {w:.6f} ({at[0]} k{at[1]} {at[2]}); 1.25 x {w:.6f} = {float(need):.6f} -> "
          f"ceil({float(need):.6f} x {GRID}) / {GRID} = {tol.numerator}/{tol.denominator} = {float(tol):.3f}")
    found = re.search(rf"^{name} = ([0-9.]+)\s*$", SRC, re.M)
    in_tests = Fraction(found.group(1)) if found else None
    in_instr = f"{float(tol):.3f} for" not in INSTR
    print(f"    tests/test_state.py {name} = {found.group(1) if found else 'not found'}: "
          f"{'equal' if in_tests == tol else 'DIFFERS, update it'}"
          + ("; instruction.md does not state it" if in_instr else "; stated in instruction.md"))
print(f"\n{len(rows)} fits; per method worst (A / |rho| / f / q):")
for m in METHODS:
    sub = [r for r in rows if r[0] == m]
    if sub:
        print(f"  {m:8s} " + " / ".join(f"{max(abs(r[3 + c]) for r in sub):.4f}" for c in range(4))
              + f"  ({len(sub)} fits, k = {sorted({r[1] for r in sub})})")
if missing:
    print(f"WARNING: {len(missing)} calibration fits missing: {' '.join(missing)}")

dev_truth = dev / "dev_truth.json"
if dev_truth.exists():
    dt = json.loads(dev_truth.read_text())
    print()
    print("reference on the development files (not part of the rule):")
    for i in (1, 2, 3):
        f = FITS / "ref" / f"dev_{i}.json"
        if f.exists():
            e = errs(json.loads(f.read_text()), dt[f"dataset_{i}"])
            print(f"  dataset_{i}: A {e[0]:.4f}  rho {e[1]:+.4f}  f {e[2]:.4f}  q {e[3]:.4f}")

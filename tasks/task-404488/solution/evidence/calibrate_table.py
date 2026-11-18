"""Calibration table and tolerance arithmetic (superseded-reaction-reflexivity, #404488).

Correct methods over the whole stated class: the reference (solution/estimate.py) and the two correct alternatives
(alternatives.py, variants a and b). Fits (dev/task-404488/v3cal): the reference on the six shipped hidden files
(k = 0, truth tests/data/ground_truth.json), on three fresh realisations of every hidden specification
(generate_data.py --only hidden/dataset_<h> --seed-offset K, seed + 1000 K, K = 1, 2, 3) and on four realisations of
each of the three class-edge specifications (edge_specs.py, k = 0-3); alt_a and alt_b on the shipped files, the first
fresh realisation (K = 1) and two realisations of each class edge (k = 0, 1); and the realisation check of the
widest fit (hidden_4, K = 3: the reference with chain seeds 1 and 2, both alternatives; outlier_check.txt). Every fit
that exists is used: v3cal/fits/<method>/<file>_k<K>[_seed<S>].json against v3cal/data/<file>_k<K>/truth.json.
Rule (fixed before the v3 fits ran, PROJECT_LOG section 14): each tolerance is the smallest multiple of 0.005 that
is at least 1.25 x the worst absolute error over all these fits, hidden specifications and class edges together, for the four checked quantities: every branching-matrix entry (TOL_A), the spectral radius of the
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
FITS = dev / "v3cal" / "fits"
DATA = dev / "v3cal" / "data"
METHODS = ("ref", "alt_a", "alt_b")
OFFSETS = {"ref": (1, 2, 3), "alt_a": (1,), "alt_b": (1,)}
EDGE_K = {"ref": (0, 1, 2, 3), "alt_a": (0, 1), "alt_b": (0, 1)}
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
PAT = re.compile(r"^(hidden_[1-6]|edge_[1-3])_k(\d+)(?:_seed(\d+))?\.json$")
for m in METHODS:
    planned = {f"hidden_{h}_k{k}.json" for h in range(1, 7) for k in (0,) + OFFSETS[m]}
    planned |= {f"{e}_k{k}.json" for e in ("edge_1", "edge_2", "edge_3") for k in EDGE_K[m]}
    missing += [f"v3cal/fits/{m}/{n}" for n in sorted(planned) if not (FITS / m / n).exists()]
    for f in sorted((FITS / m).glob("*.json")):              # every fit that exists, extra chain seeds included
        mm = PAT.match(f.name)
        if not mm:
            continue
        name, k, sd = mm.group(1), int(mm.group(2)), mm.group(3)
        t = json.loads((DATA / f"{name}_k{k}" / "truth.json").read_text())
        if name.startswith("hidden"):
            if k == 0:                                        # the shipped file: its truth is the graded one
                assert t == GT[name], f"v3cal/data/{name}_k0 is not the shipped {name}"
            else:
                assert t["seed"] == GT[name]["seed"] and t["seed_offset"] == k,                     f"v3cal/data/{name}_k{k} is not {name} with seed offset {k}"
        label = f"{k}" if sd is None else f"{k}s{sd}"
        rows.append((m, label, name) + errs(json.loads(f.read_text()), t))

print(__doc__.split("usage")[0].strip())
print()
print("k = 0: the shipped hidden file; k >= 1: fresh realisation with seed + 1000 k; kKsS: the same file fitted with "
      "chain seed S instead of the method's fixed seed (outlier_check.txt)")
print(f"{'method':8s} {'k':>4s} {'file':>8s} {'A max':>8s} {'rho err':>8s} {'f max':>8s} {'q max':>8s}")
for m, k, h, eA, er, ef, eq in sorted(rows, key=lambda r: (METHODS.index(r[0]), r[1], r[2])):
    print(f"{m:8s} {k:>4s} {h:>9s} {eA:8.4f} {er:+8.4f} {ef:8.4f} {eq:8.4f}")
print()
if not rows:
    sys.exit("no fits found")
for col, name in enumerate(NAMES):
    vals = [abs(r[3 + col]) for r in rows]
    w = max(vals); at = rows[int(np.argmax(vals))]
    wf = Fraction(w)                                          # the exact binary value of the worst error
    need = wf * Fraction(5, 4)
    tol = Fraction(math.ceil(need * GRID), GRID)
    hid = max(abs(r[3 + col]) for r in rows if r[2].startswith("hidden"))
    print(f"{name}: worst {w:.6f} ({at[0]} k{at[1]} {at[2]}); 1.25 x {w:.6f} = {float(need):.6f} -> "
          f"ceil({float(need):.6f} x {GRID}) / {GRID} = {tol.numerator}/{tol.denominator} = {float(tol):.3f}"
          f"   (hidden specifications alone: worst {hid:.6f})")
    found = re.search(rf"^{name} = ([0-9.]+)\s*$", SRC, re.M)
    in_tests = Fraction(found.group(1)) if found else None
    in_instr = f"{float(tol):.3f} for" not in INSTR
    print(f"    tests/test_state.py {name} = {found.group(1) if found else 'not found'}: "
          f"{'equal' if in_tests == tol else 'DIFFERS, update it'}"
          + ("; instruction.md does not state it" if in_instr else "; stated in instruction.md"))
print(f"\n{len(rows)} fits; per method worst (A / |rho| / f / q):")
for m in METHODS:
    for kind in ("hidden", "edge"):
        sub = [r for r in rows if r[0] == m and r[2].startswith(kind)]
        if sub:
            print(f"  {m:8s} {kind:6s} " + " / ".join(f"{max(abs(r[3 + c]) for r in sub):.4f}" for c in range(4))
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

"""Calibration table and tolerance arithmetic (news-spike-reflexivity, #392870).

Correct methods: the reference (solution/estimate.py) on the six shipped hidden files (k = 0) and on fresh
realisations of every hidden specification (generate_data.py, seed offset k = 1 .. 3), and the two correct
alternatives (alternatives.py --level ar / mmpp) on k = 0 and k = 1: every fit of the laptop calibration in
CORRECT_FITS that exists (out/<method>_hidden_<h>_k<k>.json against cal/hidden_<h>_k<k>/truth.json; a fit output
holds the submission in its "answer" field).
Rule (fixed before the results): each tolerance is the smallest multiple of 0.005 that is at least 1.25 x the worst
absolute error over all these fits, for the four checked quantities: every branching-matrix entry (TOL_A), the
spectral radius of the submitted branching matrix (TOL_RHO), every endogenous fraction (TOL_F) and every news
fraction (TOL_N).

usage: python calibrate_table.py [dev_dir] > calibration_table.txt   (dev_dir default dev/task-392870)
"""
import json
import math
import sys
sys.dont_write_bytecode = True
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
dev = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else TASK.parents[1] / "dev" / "task-392870"
OUT, CAL = dev / "out", dev / "cal"
N_HIDDEN = 6
CORRECT_FITS = {"ref": (0, 1, 2, 3), "alt_ar": (0, 1), "alt_mmpp": (0, 1)}   # method -> realisations k
METHODS = tuple(CORRECT_FITS)
NAMES = ("TOL_A", "TOL_RHO", "TOL_F", "TOL_N")
STEP = Fraction(1, 200)                  # 0.005
FACTOR = Fraction(5, 4)                  # 1.25
GT = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())


def rho(A):
    return float(np.max(np.abs(np.linalg.eigvals(np.asarray(A, float)))))


def answer_of(f):
    r = json.loads(f.read_text())
    return r["answer"] if "answer" in r else r


def errs(r, t):
    A = np.asarray(r["branching_matrix"], float)
    return (float(np.abs(A - np.asarray(t["branching_matrix"])).max()),
            rho(A) - float(t["spectral_radius"]),
            float(np.abs(np.asarray(r["endogenous_fraction"]) - t["endogenous_fraction"]).max()),
            float(np.abs(np.asarray(r["news_fraction"]) - t["news_fraction"]).max()))


rows, missing = [], []
for m, ks in CORRECT_FITS.items():
    for k in ks:
        for h in range(1, N_HIDDEN + 1):
            f = OUT / f"{m}_hidden_{h}_k{k}.json"
            if not f.exists():
                missing.append(f.name)
                continue
            t = json.loads((CAL / f"hidden_{h}_k{k}" / "truth.json").read_text())
            if k == 0:                                        # the shipped file: its truth is the graded one
                g = GT[f"hidden_{h}"]
                assert np.allclose(t["branching_matrix"], g["branching_matrix"]) and \
                    t["n_trades"] == g["n_trades"], f"staged hidden_{h}_k0 is not the shipped file"
            rows.append((m, k, h) + errs(answer_of(f), t))

print(__doc__.split("usage")[0].strip())
print()
print(f"{'method':8s} {'k':>2s} {'file':>8s} {'A max':>8s} {'rho err':>8s} {'f max':>8s} {'n max':>8s}")
for m, k, h, eA, er, ef, en in sorted(rows, key=lambda r: (METHODS.index(r[0]), r[1], r[2])):
    print(f"{m:8s} {k:2d} hidden_{h} {eA:8.4f} {er:+8.4f} {ef:8.4f} {en:8.4f}")
print()
if not rows:
    sys.exit("no fits found")
for col, name in enumerate(NAMES):
    vals = [abs(r[3 + col]) for r in rows]
    w = max(vals); at = rows[int(np.argmax(vals))]
    need = Fraction(w).limit_denominator(10 ** 9) * FACTOR
    tol = math.ceil(need / STEP) * STEP
    print(f"{name}: worst {w:.4f} ({at[0]} k{at[1]} hidden_{at[2]}); {float(FACTOR)} x {w:.4f} = {float(need):.4f} "
          f"-> {float(tol):.3f}")
print(f"\n{len(rows)} fits; per method worst (A / |rho| / f / n):")
for m in METHODS:
    sub = [r for r in rows if r[0] == m]
    if sub:
        print(f"  {m:8s} " + " / ".join(f"{max(abs(r[3 + c]) for r in sub):.4f}" for c in range(len(NAMES)))
              + f"  ({len(sub)} fits, k = {sorted({r[1] for r in sub})})")
if missing:
    print(f"WARNING: {len(missing)} planned fits missing (the rule then covers fewer fits):", " ".join(missing))

dev_truth = dev / "dev_truth.json"
if dev_truth.exists():
    dt = json.loads(dev_truth.read_text())
    print()
    print("reference on the development files (not part of the rule):")
    for i in (1, 2, 3):
        f = OUT / f"ref_dev_{i}_k0.json"
        if f.exists() and f"dataset_{i}" in dt:
            e = errs(answer_of(f), dt[f"dataset_{i}"])
            print(f"  dataset_{i}: A {e[0]:.4f}  rho {e[1]:+.4f}  f {e[2]:.4f}  n {e[3]:.4f}")

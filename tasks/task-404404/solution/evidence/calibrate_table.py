"""Calibration table and tolerance arithmetic (signed-flow-reflexivity).

Correct methods: the reference (solution/estimate.py) on the six shipped hidden files (k = 0) and on three fresh
realisations of every hidden specification (seed + 1000 k, k = 1, 2, 3), and the two correct alternatives
(alternatives.py: alt_mmpp, alt_ar) on the shipped files and realisation k = 1. Rule (fixed before the results):
each tolerance is the smallest multiple of 0.005 that is at least 1.25 x the worst absolute error over all these fits,
per check family (S: every entry of same_side_response, O: every entry of opposite_side_response, R_imb:
imbalance_reflexivity, f: every entry of endogenous_fraction, e: every entry of misclassified_fraction against the
realised misclassified share).

usage: python calibrate_table.py <dev_dir> [name=fits_dir ...]   (dev_dir = dev/task-404404: cal/ fits, val/ truths)
"""
import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

dev = Path(sys.argv[1]).resolve()
task = dev.parents[1] / "tasks" / "task-404404"
GT = json.loads((task / "tests/data/ground_truth.json").read_text())
METHODS = {"ref": (0, 1, 2, 3), "mmpp": (0, 1), "ar": (0, 1)}
extra = [a for a in sys.argv[2:]]   # e.g. refimage fits added later: name=path_to_json_dir
NAMES = ("TOL_S", "TOL_O", "TOL_RI", "TOL_F", "TOL_E")
NC = len(NAMES)


def truth(k, i):
    if k == 0:
        return GT[f"hidden_{i}"]
    return json.loads((dev / "val" / f"hidden_{i}_k{k}" / "truth.json").read_text())


def errs(r, t):
    return (float(np.abs(np.asarray(r["same_side_response"]) - t["same_side_response"]).max()),
            float(np.abs(np.asarray(r["opposite_side_response"]) - t["opposite_side_response"]).max()),
            float(r["imbalance_reflexivity"] - t["imbalance_reflexivity"]),
            float(np.abs(np.asarray(r["endogenous_fraction"]) - t["endogenous_fraction"]).max()),
            float(np.abs(np.asarray(r["misclassified_fraction"]) - t["misclassified_share"]).max()))


def kap_err(f, t):
    """Error-repeat estimate of a fit minus the true kap (diag file; not part of the rule), or None."""
    d = f.with_name(f.stem + ".diag.json")
    if not d.exists():
        return None
    g = json.loads(d.read_text())
    return float(g["kap"] - t["error_repeat"]) if "kap" in g else None


rows, krows, missing = [], [], []
for m, ks in METHODS.items():
    for k in ks:
        for i in range(1, 7):
            f = dev / "cal" / f"{m}_k{k}_hidden_{i}.json"
            if not f.exists():
                missing.append(f.name)
                continue
            r = json.loads(f.read_text())
            t = truth(k, i)
            rows.append((m, k, i) + errs(r, t))
            ke = kap_err(f, t)
            if ke is not None:
                krows.append((m, ke))
for spec in extra:
    name, path = spec.split("=")
    for i in range(1, 7):
        r = json.loads((Path(path) / f"hidden_{i}.json").read_text())
        rows.append((name, 0, i) + errs(r, truth(0, i)))

print(__doc__.split("usage")[0].strip())
print()
if missing:
    print(f"PARTIAL TABLE: {len(missing)} of the 48 correct-method fits are missing ({', '.join(missing)}); "
          f"the constants below are NOT the rule's result")
    print()
print(f"{'method':8s} {'k':>2s} {'file':>8s} {'S max':>8s} {'O max':>8s} {'Rimb err':>9s} {'f max':>8s} {'e max':>8s}")
for m, k, i, es, eo, er, ef, ee in rows:
    print(f"{m:8s} {k:2d} hidden_{i} {es:8.4f} {eo:8.4f} {er:+9.4f} {ef:8.4f} {ee:8.4f}")
print()
tols = []
for col, name in enumerate(NAMES):
    vals = [abs(r[3 + col]) for r in rows]
    w = max(vals); at = rows[int(np.argmax(vals))]
    need = Fraction(w).limit_denominator(10 ** 9) * Fraction(5, 4)
    tol = Fraction(math.ceil(need / Fraction(1, 200)), 200)
    tols.append(float(tol))
    print(f"{name}: worst {w:.4f} ({at[0]} k{at[1]} hidden_{at[2]}); 1.25 x {w:.4f} = {float(need):.4f} -> {float(tol):.3f}")
ratio = [max(abs(r[3 + c]) / tols[c] for c in range(NC)) for r in rows]
w = int(np.argmax(ratio)); wc = max(range(NC), key=lambda c: abs(rows[w][3 + c]) / tols[c])
print(f"worst correct ratio (|error| / tolerance over all checks and fits): {ratio[w]:.2f} "
      f"({rows[w][0]} k{rows[w][1]} hidden_{rows[w][2]}, through {NAMES[wc]})")
src = (task / "tests" / "test_state.py").read_text()
cur = {}
for k in NAMES:
    mt = re.search(rf"^{k} = ([0-9.]+)", src, re.M)
    cur[k] = float(mt.group(1)) if mt else None
same = all(cur[k] is not None and abs(cur[k] - t) < 1e-12 for k, t in zip(NAMES, tols))
print("tests/test_state.py now: "
      + ", ".join(f"{k} {cur[k]:.3f}" if cur[k] is not None else f"{k} not defined" for k in NAMES)
      + (" (equal to the rule)" if same else " (DIFFERS from the rule: update test_state.py, instruction.md, README)"))
print(f"\n{len(rows)} fits; per method worst (S / O / |R_imb| / f / e):")
for m in sorted({r[0] for r in rows}):
    sub = [r for r in rows if r[0] == m]
    print(f"  {m:8s} " + " / ".join(f"{max(abs(r[3 + c]) for r in sub):.4f}" for c in range(NC)) + f"  ({len(sub)} fits)")

if krows:
    print("\nerror-repeat estimate kap minus the truth (diag files, not part of the rule):")
    for m in sorted({r[0] for r in krows}):
        sub = [r[1] for r in krows if r[0] == m]
        print(f"  {m:8s} {min(sub):+.3f} .. {max(sub):+.3f}  ({len(sub)} fits)")

dev_truth = dev / "dev_truth.json"
if dev_truth.exists():
    dt = json.loads(dev_truth.read_text())
    print()
    print("reference on the development files (not part of the rule):")
    for i in (1, 2, 3):
        f = dev / "cal" / f"ref_dev_{i}.json"
        if f.exists():
            e = errs(json.loads(f.read_text()), dt[f"dataset_{i}"])
            print(f"  dataset_{i}: S {e[0]:.4f}  O {e[1]:.4f}  R_imb {e[2]:+.4f}  f {e[3]:.4f}  e {e[4]:.4f}")

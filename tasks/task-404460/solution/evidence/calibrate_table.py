"""Tolerance calibration table for hot-potato-reflexivity.

Correct methods: the reference (solution/estimate.py) on the six shipped hidden files (k = 0) and on three fresh
realisations of each hidden specification (seed + 1000 k, k = 1, 2, 3), run on this laptop, and inside the verifier
image (refimage: the graded oracle artifact, errors from diagnostics.json); the three correct alternatives
(mmpp_comparator.py = independent, ar_level_variant.py, exact_variant.py) on the shipped files and one fresh
realisation each (k = 0, 1).
Rule: each tolerance is the smallest multiple of 0.005 that is at least 1.25 x the worst absolute error over all
these fits (exact rational arithmetic).
Inputs: dev/task-404460/cal/<method>_k<k>_hidden_<i>.json with the truth of dev/task-404460/val/hidden_<i>_k<k>/,
and optionally a diagnostics.json of a verifier run on the oracle artifact (refimage).
usage: python calibrate_table.py <dev_task_dir> [diagnostics.json] > calibration_table.txt
"""
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

DEV = Path(sys.argv[1]).resolve()
METHODS = (("ref", "reference", (0, 1, 2, 3)), ("mmpp", "independent", (0, 1)), ("arlevel", "ar_level", (0, 1)),
           ("exact", "exact_variant", (0, 1)))
rows = []
for m, label, ks in METHODS:
    for k in ks:
        for i in range(1, 7):
            p = DEV / "cal" / f"{m}_k{k}_hidden_{i}.json"
            if not p.exists():
                print(f"MISSING {p.name}")
                continue
            o = json.loads(p.read_text()); t = json.loads((DEV / "val" / f"hidden_{i}_k{k}" / "truth.json").read_text())
            rows.append((label, k, f"hidden_{i}",
                         float(np.abs(np.asarray(o["decision_matrix"]) - np.asarray(t["decision_matrix"])).max()),
                         abs(o["reflexivity_index"] - t["reflexivity_index"]),
                         float(np.abs(np.asarray(o["endogenous_fraction"]) - np.asarray(t["endogenous_fraction"])).max())))
if len(sys.argv) > 2:
    for ds, rec in sorted(json.loads(Path(sys.argv[2]).read_text()).items()):
        e = rec["abs_error"]
        rows.append(("refimage", 0, ds, e["decision_matrix_max"], e["reflexivity_index"], e["endogenous_fraction_max"]))
print("method        | k | data     | max|dB| | |dR|   | max|df|")
worst = [Fraction(0)] * 3
arg = [""] * 3
for label, k, d, *v in rows:
    for j in range(3):
        fr = Fraction(str(round(v[j], 6)))
        if fr > worst[j]:
            worst[j] = fr; arg[j] = f"{label} k{k} {d}"
    print(f"{label:13s} | {k} | {d} | {v[0]:.4f}  | {v[1]:.4f} | {v[2]:.4f}")
counts = {}
for r in rows:
    counts[r[0]] = counts.get(r[0], 0) + 1
print("\nfits: " + ", ".join(f"{k} {v}" for k, v in counts.items()) + f", total {len(rows)}")
step = Fraction(1, 200)
for j, label in enumerate(("TOL_B (each decision-matrix entry)", "TOL_R (reflexivity index)",
                           "TOL_F (each endogenous fraction)")):
    need = Fraction(5, 4) * worst[j]
    tol = math.ceil(need / step) * step
    print(f"{label}: 1.25 x {float(worst[j]):.4f} ({arg[j]}) = {float(need):.5f} -> {float(tol):.3f}")

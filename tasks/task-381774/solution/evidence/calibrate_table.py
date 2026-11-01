"""Tolerance calibration table for task 381774.

Correct methods: the reference (solution/estimate.py) on the six shipped hidden files, run on this laptop
(Windows) and inside the verifier image (refimage: the graded oracle artifact, errors from diagnostics.json; the
same seed follows a different MCMC path under another platform's floating point), and on three fresh
realisations of each hidden specification (seed + 1000 k, k = 1, 2, 3); the correct alternatives
(mmpp_comparator.py, ar_level_variant.py, exact_variant.py) on the six shipped files.
Rule: each tolerance is the smallest multiple of 0.005 that is at least 1.25 x the worst absolute error over all
these fits (exact rational arithmetic).
Inputs: the fit outputs <method>_k<k>_hidden_dataset_<n>.json (written by run_queue.sh, each with an `err`
block from the realisation's truth.json) in the directory given as the first argument.
usage: python calibrate_table.py CAL_OUT_DIR > calibration_table.txt
"""
import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path

CORRECT = ("ref", "refimage", "independent", "ar_level", "exact_variant")
out = Path(sys.argv[1])
fits = {}
for p in sorted(out.glob("*.json")):
    m = re.match(r"(.+)_k(\d)_(hidden_dataset_\d)\.json$", p.name)
    if not m or m.group(1) not in CORRECT:
        continue
    method, k, name = m.group(1), int(m.group(2)), m.group(3)
    if method != "ref" and k > 1:
        continue
    r = json.load(open(p))
    if "err" not in r:            # placeholder of a fit that was not run
        continue
    e = r["err"]
    fits[(method, k, name)] = dict(A=abs(e["maxA"]), rho=abs(e["drho"]), f=max(abs(x) for x in e["df"]),
                                   secs=r.get("seconds", 0.0))
print("method        | k | data             | secs  | max|dA| | |drho|  | max|df|")
worst = {"A": Fraction(0), "rho": Fraction(0), "f": Fraction(0)}
arg = {}
for (m, k, d), v in sorted(fits.items()):
    for key in ("A", "rho", "f"):
        fr = Fraction(str(round(v[key], 6)))
        if fr > worst[key]:
            worst[key] = fr; arg[key] = f"{m} k{k} {d}"
    print(f"{m:13s} | {k} | {d:16s} | {v['secs']:5.0f} | {v['A']:.4f}  | {v['rho']:.4f} | {v['f']:.4f}")
print("\nfits: " + ", ".join(f"{m} {sum(1 for (x, _, _) in fits if x == m)}" for m in CORRECT) + f", total {len(fits)}")
step = Fraction(1, 200)
for key, label in (("A", "TOL_A (each matrix entry)"), ("rho", "TOL_RHO (spectral radius)"),
                   ("f", "TOL_F (each response fraction)")):
    need = Fraction(5, 4) * worst[key]
    tol = math.ceil(need / step) * step
    print(f"{label}: 1.25 x {float(worst[key]):.4f} ({arg[key]}) = {float(need):.5f} -> {float(tol):.3f}")

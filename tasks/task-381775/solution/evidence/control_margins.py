"""Worst check / tolerance per shipped hidden file for every stored estimate: the reference (oracle_answers.json), the
negative science controls (replay_answers.json), the approximations if any (approximation_answers.json) and, if
present, the correct alternatives' fits (dev/task-381775/v2/out/{grid,ou,fine}_h<h>_k0.json), with the tolerances of
tests/test_state.py. A ratio above 1 fails that file.
usage: python control_margins.py [task_dir] [fits_dir] > control_margins.txt
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1]
FITS = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else TASK.parents[1] / "dev" / "task-381775" / "v2" / "out"
src = (TASK / "tests" / "test_state.py").read_text(encoding="utf-8")
TOL = {k: float(re.search(rf"^{k} = ([0-9.]+)\s*$", src, re.M).group(1)) for k in ("TOL_A", "TOL_RHO", "TOL_F")}
gt = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
sha_of = {ds: hashlib.sha256((TASK / "tests" / "data" / ds / "hidden_events.csv").read_bytes()).hexdigest() for ds in gt}
methods = {"reference": json.loads((HERE / "oracle_answers.json").read_text())}
methods.update(json.loads((HERE / "replay_answers.json").read_text()))
if (HERE / "approximation_answers.json").exists():
    methods.update({f"{m} (approximation)": a for m, a in json.loads((HERE / "approximation_answers.json").read_text()).items()})
for alt, label in (("grid", "independent (fit)"), ("ou", "ou_level (fit)"), ("fine", "fine_variant (fit)")):
    files = {ds: FITS / f"{alt}_h{ds.split('_')[1]}_k0.json" for ds in gt}
    if all(f.exists() for f in files.values()):
        methods[label] = {sha_of[ds]: json.loads(f.read_text()) for ds, f in files.items()}

print(f"worst check / tolerance per hidden file (A {TOL['TOL_A']}, rho {TOL['TOL_RHO']}, f {TOL['TOL_F']}); > 1 fails "
      "that file; the letter names the worst check (A matrix entry, R spectral radius, f caused fraction)")
print("%-28s " % "estimate" + " ".join("%9s" % ds for ds in sorted(gt)) + "   files failed  range")
for name in methods:
    row, nfail = [], 0
    for ds in sorted(gt):
        a = methods[name][sha_of[ds]]; t = gt[ds]
        A = np.asarray(a["cascade_matrix"], float); T = np.asarray(t["cascade_matrix"])
        r = {"A": np.abs(A - T).max() / TOL["TOL_A"],
             "R": abs(max(abs(np.linalg.eigvals(A))) - t["spectral_radius"]) / TOL["TOL_RHO"],
             "f": np.abs(np.asarray(a["caused_fraction"], float) - t["caused_fraction"]).max() / TOL["TOL_F"]}
        w = max(r, key=r.get)
        row.append((r[w], w)); nfail += r[w] > 1
    vals = [x for x, _ in row]
    print("%-28s " % name + " ".join("%8.2f%s" % (x, w) for x, w in row)
          + "   %d of 6       %.2f-%.2f" % (nfail, min(vals), max(vals)))

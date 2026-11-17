"""Worst check / tolerance per shipped hidden file for every stored estimate (the reference in oracle_answers.json,
the negative science controls in replay_answers.json and, if present, the correct alternatives' laptop fits
dev/task-392762/cal/out/{alt_ar,alt_mmpp}_hidden_<h>_k0.json), with the tolerances of tests/test_state.py. A ratio
above 1 fails that file. Checks: A = every branching-matrix entry, R = spectral radius of the submitted matrix,
f = endogenous fractions, a = anticipatory fractions.
usage: python control_margins.py [dev_task_dir] > control_margins.txt
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
DEV = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else TASK.parents[1] / "dev" / "task-392762"
src = (TASK / "tests" / "test_state.py").read_text(encoding="utf-8")
TOL = {}
for k in ("TOL_A", "TOL_RHO", "TOL_F", "TOL_AF"):
    m = re.search(rf"^{k} = ([0-9.]+)\s*$", src, re.M)
    if m is None:
        sys.exit(f"{k} is not a number in tests/test_state.py yet (placeholder?): fill the tolerances first")
    TOL[k] = float(m.group(1))
truth = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
oracle = json.loads((HERE / "oracle_answers.json").read_text())
order = {s: v["order"] for s, v in oracle.items()}
sha_of = {i: s for s, i in order.items()}
methods = {"reference": oracle}
methods.update(json.loads((HERE / "replay_answers.json").read_text()))
approx_file = HERE / "approximation_answers.json"           # exo, indep: approximations, not negative controls
if approx_file.exists():
    methods.update({f"{m} (approximation)": a for m, a in json.loads(approx_file.read_text()).items()})
for alt in ("alt_ar", "alt_mmpp"):
    files = [DEV / "cal" / "out" / f"{alt}_hidden_{h}_k0.json" for h in range(1, 7)]
    if all(f.exists() for f in files):
        methods[f"{alt} (laptop fit)"] = {sha_of[h]: json.loads(f.read_text()) for h, f in enumerate(files, 1)}


def ratios(o, t):
    A = np.asarray(o["branching_matrix"], float)
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    return {"A": np.abs(A - np.asarray(t["branching_matrix"])).max() / TOL["TOL_A"],
            "R": abs(rho - t["spectral_radius"]) / TOL["TOL_RHO"],
            "f": np.abs(np.asarray(o["endogenous_fraction"]) - np.asarray(t["endogenous_fraction"])).max() / TOL["TOL_F"],
            "a": np.abs(np.asarray(o["anticipatory_fraction"]) - np.asarray(t["anticipatory_fraction"])).max()
            / TOL["TOL_AF"]}


print(f"tolerances: A {TOL['TOL_A']}, R {TOL['TOL_RHO']}, f {TOL['TOL_F']}, a {TOL['TOL_AF']}; entries: worst ratio "
      f"per file (and which check: A = branching_matrix, R = spectral radius, f = endogenous, a = anticipatory); "
      f"files failed of 6")
for m, ans in methods.items():
    cells, nfail = [], 0
    for s, h in sorted(order.items(), key=lambda x: x[1]):
        r = ratios(ans[s], truth[f"hidden_{h}"])
        w = max(r, key=r.get)
        nfail += r[w] > 1
        cells.append(f"{r[w]:5.2f}{w:<2s}")
    print(f"{m:24s} " + " ".join(cells) + f"   failed {nfail}/6")

print("\nwithout the anticipatory check (worst of A, R, f per file; the spectral-radius error of the submitted matrix):")
for m, ans in methods.items():
    cells, errs, nfail = [], [], 0
    for s, h in sorted(order.items(), key=lambda x: x[1]):
        t = truth[f"hidden_{h}"]
        r = ratios(ans[s], t)
        w = max(("A", "R", "f"), key=r.get)
        nfail += r[w] > 1
        cells.append(f"{r[w]:5.2f}{w:<2s}")
        A = np.asarray(ans[s]["branching_matrix"], float)
        errs.append(f"{float(np.max(np.abs(np.linalg.eigvals(A)))) - t['spectral_radius']:+.3f}")
    print(f"{m:24s} " + " ".join(cells) + f"   failed {nfail}/6   rho error " + " ".join(errs))

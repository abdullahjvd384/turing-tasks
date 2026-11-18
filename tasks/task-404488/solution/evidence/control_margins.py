"""Worst check / tolerance per shipped hidden file for every stored estimate (the reference in oracle_answers.json,
the negative science controls in replay_answers.json and, if present, the correct alternatives' laptop fits
dev/task-404488/v3cal/fits/{alt_a,alt_b}/hidden_<h>_k0.json), with the tolerances of tests/test_state.py. A ratio above 1
fails that file. Checks: A = every branching-matrix entry, R = spectral radius of the submitted matrix,
f = endogenous fractions, q = abandoned shares.
usage: python control_margins.py [dev_task_dir] > control_margins.txt
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
DEV = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else TASK.parents[1] / "dev" / "task-404488"
src = (TASK / "tests" / "test_state.py").read_text(encoding="utf-8")
TOL = {}
for k in ("TOL_A", "TOL_RHO", "TOL_F", "TOL_Q"):
    m = re.search(rf"^{k} = ([0-9.]+)\s*$", src, re.M)
    if m is None:
        sys.exit(f"{k} is not a number in tests/test_state.py yet: fill the tolerances first")
    TOL[k] = float(m.group(1))
truth = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
oracle = json.loads((HERE / "oracle_answers.json").read_text())
order = {s: v["order"] for s, v in oracle.items()}
sha_of = {i: s for s, i in order.items()}
methods = {"reference": oracle}
methods.update(json.loads((HERE / "replay_answers.json").read_text()))
for alt in ("alt_a", "alt_b"):
    files = [DEV / "v3cal" / "fits" / alt / f"hidden_{h}_k0.json" for h in range(1, 7)]
    if all(f.exists() for f in files):
        methods[f"{alt} (laptop fit)"] = {sha_of[h]: json.loads(f.read_text()) for h, f in enumerate(files, 1)}


def ratios(o, t):
    A = np.asarray(o["branching_matrix"], float)
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    return {"A": np.abs(A - np.asarray(t["branching_matrix"])).max() / TOL["TOL_A"],
            "R": abs(rho - t["spectral_radius"]) / TOL["TOL_RHO"],
            "f": np.abs(np.asarray(o["endogenous_fraction"]) - np.asarray(t["endogenous_fraction"])).max() / TOL["TOL_F"],
            "q": np.abs(np.asarray(o["abandoned_share"]) - np.asarray(t["abandoned_share"])).max() / TOL["TOL_Q"]}


print(f"tolerances: A {TOL['TOL_A']}, R {TOL['TOL_RHO']}, f {TOL['TOL_F']}, q {TOL['TOL_Q']}; entries: worst ratio "
      f"per file (and which check: A = branching_matrix, R = spectral radius, f = endogenous, q = abandoned); "
      f"files failed of 6")
for m, ans in methods.items():
    cells, nfail = [], 0
    for s, h in sorted(order.items(), key=lambda x: x[1]):
        r = ratios(ans[s], truth[f"hidden_{h}"])
        w = max(r, key=r.get)
        nfail += r[w] > 1
        cells.append(f"{r[w]:5.2f}{w:<2s}")
    print(f"{m:24s} " + " ".join(cells) + f"   failed {nfail}/6")

print("\nper check: worst ratio over the six files (A / R / f / q), and the number of files that check fails")
for m, ans in methods.items():
    per = {c: [] for c in "ARfq"}
    for s, h in sorted(order.items(), key=lambda x: x[1]):
        r = ratios(ans[s], truth[f"hidden_{h}"])
        for c in per:
            per[c].append(r[c])
    print(f"{m:24s} " + "  ".join(f"{c} {max(v):5.2f} ({sum(x > 1 for x in v)}/6)" for c, v in per.items()))

print("\nwithout the abandoned-share check (worst of A, R, f per file; the spectral-radius error of the submitted matrix):")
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

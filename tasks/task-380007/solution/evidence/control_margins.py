"""Worst check / tolerance per shipped hidden file for every stored estimate (the reference in oracle_answers.json,
the negative science controls in replay_answers.json and, if present, the correct alternatives' laptop fits
dev/task-380007/cal/out/{alt_ar,alt_mmpp}_hidden_<h>_k0.json), with the tolerances of tests/test_state.py. A ratio
above 1 fails that file. Checks: A = every response-matrix entry, K = damping, R = spectral radius of damping x
response matrix, f = endogenous fractions.
usage: python control_margins.py [dev_task_dir] > control_margins.txt
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
DEV = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else TASK.parents[1] / "dev" / "task-380007"
src = (TASK / "tests" / "test_state.py").read_text(encoding="utf-8")
TOL = {}
for k in ("TOL_A", "TOL_K", "TOL_RHO", "TOL_F"):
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
for alt in ("alt_ar", "alt_mmpp"):
    files = [DEV / "cal" / "out" / f"{alt}_hidden_{h}_k0.json" for h in range(1, 7)]
    if all(f.exists() for f in files):
        methods[f"{alt} (laptop fit)"] = {sha_of[h]: json.loads(f.read_text()) for h, f in enumerate(files, 1)}


def ratios(o, t):
    A = np.asarray(o["response_matrix"], float); k = float(o["damping"])
    rho = float(np.max(np.abs(np.linalg.eigvals(k * A))))
    return {"A": np.abs(A - np.asarray(t["response_matrix"])).max() / TOL["TOL_A"],
            "K": abs(k - t["damping"]) / TOL["TOL_K"],
            "R": abs(rho - t["feedback_radius"]) / TOL["TOL_RHO"],
            "f": np.abs(np.asarray(o["endogenous_fraction"]) - np.asarray(t["endogenous_fraction"])).max() / TOL["TOL_F"]}


print(f"tolerances: A {TOL['TOL_A']}, K {TOL['TOL_K']}, R {TOL['TOL_RHO']}, f {TOL['TOL_F']}; entries: worst ratio "
      f"per file (and which check: A = response_matrix, K = damping, R = spectral radius of damping x matrix, "
      f"f = endogenous); files failed of 6")
for m, ans in methods.items():
    cells, nfail = [], 0
    for s, h in sorted(order.items(), key=lambda x: x[1]):
        r = ratios(ans[s], truth[f"hidden_{h}"])
        w = max(r, key=r.get)
        nfail += r[w] > 1
        cells.append(f"{r[w]:5.2f}{w:<2s}")
    print(f"{m:24s} " + " ".join(cells) + f"   failed {nfail}/6")

print("\nper check (ratio of every check on every file; > 1 fails):")
for m, ans in methods.items():
    print(f"{m:24s} " + " | ".join(
        " ".join(f"{c}{v:.2f}" for c, v in ratios(ans[s], truth[f'hidden_{h}']).items())
        for s, h in sorted(order.items(), key=lambda x: x[1])))

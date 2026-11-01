"""Worst check / tolerance per shipped hidden file for every stored estimate (oracle_answers.json and
replay_answers.json), with the tolerances of tests/test_state.py. A ratio above 1 fails that file.
usage: python control_margins.py > control_margins.txt
"""
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
src = (TASK / "tests" / "test_state.py").read_text()
TOL = {k: float(re.search(rf"^{k} = ([0-9.]+)", src, re.M).group(1)) for k in ("TOL_B", "TOL_R", "TOL_F")}
truth = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
oracle = json.loads((HERE / "oracle_answers.json").read_text())
order = {s: v["order"] for s, v in oracle.items()}
methods = {"reference": oracle}
methods.update(json.loads((HERE / "replay_answers.json").read_text()))
print(f"tolerances: B {TOL['TOL_B']}, R {TOL['TOL_R']}, f {TOL['TOL_F']}; entries: worst ratio per file "
      f"(and which check: B, R or f); files failed of 6")
for m, ans in methods.items():
    cells, nfail = [], 0
    for s, i in sorted(order.items(), key=lambda x: x[1]):
        o, t = ans[s], truth[f"hidden_{i}"]
        r = {"B": np.abs(np.asarray(o["decision_matrix"]) - np.asarray(t["decision_matrix"])).max() / TOL["TOL_B"],
             "R": abs(o["reflexivity_index"] - t["reflexivity_index"]) / TOL["TOL_R"],
             "f": np.abs(np.asarray(o["endogenous_fraction"]) - np.asarray(t["endogenous_fraction"])).max() / TOL["TOL_F"]}
        w = max(r, key=r.get)
        nfail += r[w] > 1
        cells.append(f"{r[w]:5.2f}{w}")
    print(f"{m:14s} " + " ".join(cells) + f"   failed {nfail}/6")

"""Worst check / tolerance per shipped hidden file for every stored estimate (the reference in oracle_answers.json,
the negative science controls in replay_answers.json and, if present, the correct alternatives' fit outputs
dev/task-404404/cal/{mmpp,ar}_k0_hidden_<i>.json), with the tolerances of tests/test_state.py. A ratio above 1
fails that file. usage: python control_margins.py [dev_task_dir] > control_margins.txt
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
DEV = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else TASK.parents[1] / "dev" / "task-404404"
src = (TASK / "tests" / "test_state.py").read_text()
TOL = {}
for k in ("TOL_S", "TOL_O", "TOL_RI", "TOL_F", "TOL_E"):
    m = re.search(rf"^{k} = ([0-9.]+)", src, re.M)
    if m is None:
        sys.exit(f"{k} is not defined in tests/test_state.py")
    TOL[k] = float(m.group(1))
truth = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
oracle = json.loads((HERE / "oracle_answers.json").read_text())
order = {s: v["order"] for s, v in oracle.items()}
methods = {"reference": oracle}
methods.update(json.loads((HERE / "replay_answers.json").read_text()))
for alt in ("mmpp", "ar"):
    files = [DEV / "cal" / f"{alt}_k0_hidden_{i}.json" for i in range(1, 7)]
    if all(f.exists() for f in files):
        sha_of = {i: s for s, i in order.items()}
        methods[f"alt_{alt} (laptop fit)"] = {sha_of[i]: json.loads(f.read_text()) for i, f in enumerate(files, 1)}


def ratios(o, t):
    return {"S": np.abs(np.asarray(o["same_side_response"]) - np.asarray(t["same_side_response"])).max() / TOL["TOL_S"],
            "O": np.abs(np.asarray(o["opposite_side_response"]) - np.asarray(t["opposite_side_response"])).max()
            / TOL["TOL_O"],
            "R": abs(o["imbalance_reflexivity"] - t["imbalance_reflexivity"]) / TOL["TOL_RI"],
            "f": np.abs(np.asarray(o["endogenous_fraction"]) - np.asarray(t["endogenous_fraction"])).max() / TOL["TOL_F"],
            "e": np.abs(np.asarray(o["misclassified_fraction"]) - np.asarray(t["misclassified_share"])).max()
            / TOL["TOL_E"]}


print(f"tolerances: S {TOL['TOL_S']}, O {TOL['TOL_O']}, R_imb {TOL['TOL_RI']}, f {TOL['TOL_F']}, e {TOL['TOL_E']}; "
      f"entries: worst ratio per file (and which check: S = same_side_response, O = opposite_side_response, "
      f"R = imbalance_reflexivity, f = endogenous_fraction, e = misclassified_fraction); files failed of 6")
for m, ans in methods.items():
    cells, nfail = [], 0
    for s, i in sorted(order.items(), key=lambda x: x[1]):
        r = ratios(ans[s], truth[f"hidden_{i}"])
        w = max(r, key=r.get)
        nfail += r[w] > 1
        cells.append(f"{r[w]:5.2f}{w:<2s}")
    print(f"{m:24s} " + " ".join(cells) + f"   failed {nfail}/6")

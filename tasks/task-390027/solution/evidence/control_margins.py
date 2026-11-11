"""Worst check / tolerance per shipped hidden file for every stored estimate (the reference in oracle_answers.json,
the negative science controls in replay_answers.json and, if present, the correct alternatives' fit outputs
dev/task-390027/cal/{mmpp,ar}_k0_hidden_<i>.json), with the tolerances of tests/test_state.py. A ratio above 1
fails that file. usage: python control_margins.py [dev_task_dir] > control_margins.txt
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
DEV = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else TASK.parents[1] / "dev" / "task-390027"
src = (TASK / "tests" / "test_state.py").read_text()
TOL = {k: float(re.search(rf"^{k} = ([0-9.]+)", src, re.M).group(1)) for k in ("TOL_B", "TOL_R", "TOL_F", "TOL_S")}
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
    return {"B": np.abs(np.asarray(o["response_matrix"]) - np.asarray(t["response_matrix"])).max() / TOL["TOL_B"],
            "R": abs(o["reflexivity"] - t["reflexivity"]) / TOL["TOL_R"],
            "f": np.abs(np.asarray(o["endogenous_fraction"]) - np.asarray(t["endogenous_fraction"])).max() / TOL["TOL_F"],
            "s": np.abs(np.asarray(o["shock_fraction"]) - np.asarray(t["shock_fraction"])).max() / TOL["TOL_S"]}


print(f"tolerances: B {TOL['TOL_B']}, R {TOL['TOL_R']}, f {TOL['TOL_F']}, s {TOL['TOL_S']}; entries: worst ratio "
      f"per file (and which check: B = response_matrix, R = reflexivity, f = endogenous_fraction, "
      f"s = shock_fraction); files failed of 6")
for m, ans in methods.items():
    cells, nfail = [], 0
    for s, i in sorted(order.items(), key=lambda x: x[1]):
        r = ratios(ans[s], truth[f"hidden_{i}"])
        w = max(r, key=r.get)
        nfail += r[w] > 1
        cells.append(f"{r[w]:5.2f}{w:<2s}")
    print(f"{m:24s} " + " ".join(cells) + f"   failed {nfail}/6")

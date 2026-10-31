"""Worst error / tolerance per hidden file for every stored estimate (replay controls, correct alternatives,
the reference's stored estimates, the fixed answer), with the verifier's tolerances (read from tests/test_state.py).
usage: python control_margins.py > ../../../tasks/task-394683/solution/evidence/control_margins.txt"""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T = HERE.parents[2] / "tasks" / "task-394683" / "tests" / "data"
gt = json.load(open(T / "ground_truth.json"))
sha = {hashlib.sha256((T / k / "hidden_trades.csv").read_bytes()).hexdigest(): k for k in gt}
rep = json.load(open(HERE / "replay_answers.json"))
rep["reference (stored)"] = json.load(open(HERE / "oracle_answers.json"))
fx = json.load(open(HERE / "fixed_answer.json"))
rep["fixed_answer"] = {s: fx for s in sha}
import re
_src = (HERE.parents[2] / "tasks" / "task-394683" / "tests" / "test_state.py").read_text()
TA, TR, TF = (float(re.search(rf"^{k} = ([0-9.]+)", _src, re.M).group(1)) for k in ("TOL_A", "TOL_RHO", "TOL_F"))
print("control          | files failing | worst-error / tolerance on hidden_1 .. hidden_6 (worst of the 3 checks)")
for name, d in rep.items():
    ratios = []
    for s, est in sorted(d.items(), key=lambda kv: sha[kv[0]]):
        t = gt[sha[s]]
        A = np.asarray(est["branching_matrix"]); f = np.asarray(est["endogenous_fraction"])
        ratios.append(max(np.abs(A - np.asarray(t["branching_matrix"])).max() / TA,
                          abs(max(abs(np.linalg.eigvals(A))) - t["spectral_radius"]) / TR,
                          np.abs(f - np.asarray(t["endogenous_fraction"])).max() / TF))
    print(f"{name:16s} | {sum(r > 1 for r in ratios)}/6 | " + " ".join(f"{r:.2f}" for r in ratios))

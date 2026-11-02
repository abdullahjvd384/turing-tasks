"""Worst check / tolerance per hidden file for every stored estimate (replay_answers.json, oracle_answers.json).
usage: python control_margins.py <task_dir> > control_margins.txt"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

TASK = Path(sys.argv[1]); HERE = Path(__file__).resolve().parent
TOL = {"A": 0.055, "rho": 0.030, "f": 0.050}
gt = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
key = {hashlib.sha256((TASK / "tests" / "data" / ds / "hidden_events.csv").read_bytes()).hexdigest(): ds for ds in gt}
answers = json.loads((HERE / "replay_answers.json").read_text())
answers["oracle (laptop fit)"] = {k: v for k, v in json.loads((HERE / "oracle_answers.json").read_text()).items()}
print("worst check / tolerance per hidden file (A 0.055, rho 0.030, f 0.050); > 1 fails that file")
print("%-20s " % "estimate" + " ".join("%9s" % ds for ds in sorted(gt)) + "   files failed")
for name in sorted(answers):
    row, nfail = [], 0
    for ds in sorted(gt):
        sha = [k for k, v in key.items() if v == ds][0]
        a = answers[name][sha]; t = gt[ds]
        A = np.asarray(a["cascade_matrix"]); T = np.asarray(t["cascade_matrix"])
        r = max(abs(A - T).max() / TOL["A"], abs(max(abs(np.linalg.eigvals(A))) - t["spectral_radius"]) / TOL["rho"],
                abs(np.asarray(a["caused_fraction"]) - t["caused_fraction"]).max() / TOL["f"])
        row.append(r); nfail += r > 1
    print("%-20s " % name + " ".join("%9.2f" % x for x in row) + "   %d of 6" % nfail)

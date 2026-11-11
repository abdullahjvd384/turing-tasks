"""Diagnosis of the edge_2 released-fraction bias (Auto Review Threshold-rationale FAIL, 2026-11-11): the reference
with a different release-delay grid, set before the first compilation (numba freezes module globals).
usage: python bin_probe.py GRID DATASET   (GRID: hybrid = 8 log bins 0.049-1 s + 8 linear 0.25-s bins 1-3.001 s)"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tasks", "task-404499", "solution"))
import estimate as E  # noqa: E402

grid, ds = sys.argv[1], sys.argv[2]
if grid == "hybrid":
    E.REDGE = np.r_[np.exp(np.linspace(np.log(0.049), np.log(1.0), 9))[:-1], np.linspace(1.0, 3.001, 9)]
elif grid == "lin24":
    E.REDGE = np.linspace(0.049, 3.001, 25)
E.RB = E.REDGE.size - 1
est, diag = E.fit(os.path.join(HERE, "cal", "data", ds))
ans = E.answer(est)
t = json.load(open(os.path.join(HERE, "cal", "data", ds, "truth.json")))
A = np.array(ans["branching_matrix"])
print(grid, ds, "A", round(float(np.abs(A - t["branching_matrix"]).max()), 4),
      "rho", round(float(max(abs(np.linalg.eigvals(A))) - t["spectral_radius"]), 4),
      "f", np.round(np.array(ans["endogenous_fraction"]) - t["endogenous_fraction"], 4).tolist(),
      "r", np.round(np.array(ans["released_fraction"]) - t["released_fraction"], 4).tolist(), diag["seconds"], flush=True)

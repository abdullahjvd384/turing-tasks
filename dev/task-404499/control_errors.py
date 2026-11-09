"""Errors of every computed science control (evidence/science_parts) against the shipped ground truth."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
T = json.load(open(os.path.join(HERE, "..", "..", "tasks", "task-404499", "tests", "data", "ground_truth.json")))
rows = {}
for f in sorted(os.listdir(os.path.join(HERE, "evidence", "science_parts"))):
    r = json.load(open(os.path.join(HERE, "evidence", "science_parts", f)))
    t = T[r["dataset"]]; A = np.array(r["branching_matrix"]); At = np.array(t["branching_matrix"])
    e = (np.abs(A - At).max(), abs(max(abs(np.linalg.eigvals(A))) - t["spectral_radius"]),
         np.abs(np.array(r["endogenous_fraction"]) - t["endogenous_fraction"]).max())
    rows.setdefault(r["control"], {})[r["dataset"]] = e
for c, d in rows.items():
    print(f"{c:18s} " + "  ".join(f"{k[-1]}:{v[0]:.3f}/{v[1]:.3f}/{v[2]:.3f}" for k, v in sorted(d.items())))

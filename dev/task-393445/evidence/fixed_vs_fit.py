"""Diagnostic: reference EM with the offsets fixed at the truth vs fitted (final marginal ll printed)."""
import sys, json, numpy as np
sys.path.insert(0, "tasks/task-393445/solution")
import estimate as E
d, name = sys.argv[1], sys.argv[2]
truth = json.load(open("tasks/task-393445/tests/data/ground_truth.json"))[name]
fixed = np.array(truth["pump_clock_offset_s"]) if sys.argv[3] == "true" else None
r = E.estimate(d, verbose=True, fixed_offsets=fixed)
A = np.array(r["branching_matrix"]); print("maxA", np.abs(A - np.array(truth["branching_matrix"])).max().round(3),
      "maxf", np.abs(np.array(r["endogenous_fraction"]) - truth["endogenous_fraction"]).max().round(3), A.round(3).tolist())

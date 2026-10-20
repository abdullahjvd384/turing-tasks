import sys, time, json, numpy as np
sys.path.insert(0, "tasks/task-393445/solution")
import estimate as E
d, name = sys.argv[1], sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "week"
truth = json.load(open("tasks/task-393445/tests/data/ground_truth.json"))[name]
t0 = time.time()
r, delta = E.estimate(d, offsets=mode, return_offsets=True, verbose="-v" in sys.argv)
A = np.array(r["branching_matrix"]); At = np.array(truth["branching_matrix"])
print("time", round(time.time() - t0, 1))
print("offset err max", np.abs(delta - np.array(truth["pump_clock_offset_s"])).max().round(3), np.round(delta - np.array(truth["pump_clock_offset_s"]), 3).tolist())
print("A", np.round(A, 3).tolist()); print("maxA", np.abs(A - At).max().round(3))
print("rho", round(float(max(abs(np.linalg.eigvals(A)))) - truth["spectral_radius"], 3))
print("f", np.round(r["endogenous_fraction"], 3).tolist(), np.round(truth["endogenous_fraction"], 3).tolist(), np.abs(np.array(r["endogenous_fraction"]) - truth["endogenous_fraction"]).max().round(3))

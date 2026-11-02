import importlib.util, json, sys, numpy as np
spec = importlib.util.spec_from_file_location("E", "../../tasks/task-393545/solution/estimate.py"); E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
i = sys.argv[1]
T = json.load(open("gen0/truth_k0.json"))[f"hidden_{i}"]
P = E.prep(f"stage/k0/hidden_{i}")
A, f, info = E.fit(P)
print("true lat", T["kernel"]["latency_ms"], "tau", T["kernel"]["tau_ms"])
print("est  lat", np.round(info["c"], 3), "tau", np.round(info["gamma"], 3), "iters", info["iters"])
print("A err\n", np.round(A - np.array(T["coupling_matrix"]), 3))
print("expo2/expo mean", float(P["expo2"].sum() / (3 * P["expo"].sum())))

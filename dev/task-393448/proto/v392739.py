"""#392739's reference estimator, run unchanged (negative control: fast-cluster disturbances, no marks)."""
import importlib.util, json, sys
import numpy as np
spec = importlib.util.spec_from_file_location("ref392739", r"C:/Users/Abdullah Javed/Desktop/Turing-tasks/tasks/task-392739/solution/estimate.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d, out = sys.argv[1], sys.argv[2]
r = m.fit(d)
tr = json.load(open(f"{d}/truth.json"))
A = np.asarray(r["A"]); res = dict(A=A.tolist(), rho=r["rho"], f=r["f"], a=[0.0] * 3)
res["dA"] = float(np.abs(A - np.asarray(tr["response_matrix"])).max()); res["drho"] = r["rho"] - tr["spectral_radius"]
res["df"] = float(np.abs(np.asarray(r["f"]) - tr["response_fraction"]).max()); res["da"] = float(tr["alarm_share"])
print("RESULT", d, "v392739", "dA %.4f drho %+.4f df %.4f da %.4f" % (res["dA"], res["drho"], res["df"], res["da"]))
json.dump(res, open(out, "w"), indent=1)

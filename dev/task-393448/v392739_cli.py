"""#392739's reference estimator run unchanged as a negative control (not shipped; its outputs are replayed).
Its alarm share is the share of calls it labels co-evoked (its nearest notion of alarm calls)."""
import argparse, importlib.util, json
import numpy as np
spec = importlib.util.spec_from_file_location("ref392739", r"C:/Users/Abdullah Javed/Desktop/Turing-tasks/tasks/task-392739/solution/estimate.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True); ap.add_argument("--output", required=True)
a = ap.parse_args()
r = m.fit(a.data_dir)
A = np.where(np.asarray(r["A"]) < 1e-4, 0.0, np.asarray(r["A"]))
json.dump({"response_matrix": A.round(6).tolist(), "response_fraction": np.clip(r["f"], 0, 1).round(6).tolist(),
           "alarm_share": round(float(r["fol_share"]), 6)}, open(a.output, "w"), indent=1)

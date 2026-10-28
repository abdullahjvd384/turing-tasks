"""hidden_1 diagnostic: comparator with the slow settings (dt 0.5, 14 bands, 2 starts) and the fitted parts."""
import json, time, numpy as np, pandas as pd
from whittle_flag import WhittleFlag
D = "../../../../tasks/task-392739/tests/data/hidden_1"
c = pd.read_csv(f"{D}/hidden_cases.csv"); s = json.load(open(f"{D}/hidden_surveillance.json"))
t0 = time.time()
W = WhittleFlag(c["onset"].to_numpy(float), c["age_group"].to_numpy(int), c["imported"].to_numpy(int), 3, s["days"],
                s["pi_symptom"], s["pi_trace"], 3.0, 6.0, dt=0.5, nband=14)
A, mu, sl = W.fit(starts=2)
print(json.dumps({"rho": float(max(abs(np.linalg.eigvals(A)))), "A": np.round(A, 4).tolist(), "mu": np.round(mu, 3).tolist(),
                  "n_cases": len(c), "n_imported": int(c["imported"].sum()), "seconds": round(time.time() - t0)}), flush=True)

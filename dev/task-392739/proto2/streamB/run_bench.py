"""Stream B on the shared benchmark: naive EM (detected cases as a K-type Hawkes, constant background) and the
partial-observation Whittle comparator in three variants. Writes one JSON line per dataset."""
import sys, json, time, numpy as np
from pathlib import Path
sys.path.insert(0, "..")
from em_hawkes import em
from whittle_b import Whittle
B = Path("../bench"); truth = json.loads((B / "truth.json").read_text())
names = sys.argv[1:] or sorted(truth)
for name in names:
    tr = truth[name]; z = np.load(B / f"{name}.npz"); tim, typ = z["time"], z["type"].astype(int)
    T, pi0, pi1 = tr["T"], tr["pi0"], tr["pi1"]; row = {"name": name, "rho": tr["rho"], "n_det": len(tim)}
    t0 = time.time(); An, _ = em(tim, typ, 3, T, 3.0, 6.0, iters=500); row["naive"] = float(max(abs(np.linalg.eigvals(An)))); row["t_naive"] = round(time.time() - t0)
    for lab, kw in (("w_all", dict(w_c=0.0, level=False)), ("w_cut0.2", dict(w_c=0.2, level=False)),
                    ("w_level", dict(w_c=0.0, level=True, tau_min=30.0))):
        t0 = time.time(); W = Whittle(tim, typ, 3, T, pi0, pi1, 3.0, 6.0, **kw); Ah, mu, a, tau = W.fit(starts=3)
        row[lab] = float(max(abs(np.linalg.eigvals(Ah)))); row["t_" + lab] = round(time.time() - t0)
    print(json.dumps(row), flush=True)

import sys, json, time, numpy as np
from pathlib import Path
from em_hawkes import em
from naive_flag import n2
from whittle_flag import WhittleFlag
B = Path("../bench_flag"); truth = json.loads((B / "truth.json").read_text())
for name in (sys.argv[1:] or sorted(truth)):
    tr = truth[name]; z = np.load(B / f"{name}.npz"); tim, typ, imp = z["time"], z["type"].astype(int), z["imported"].astype(int)
    T, pi0, pi1 = tr["T"], tr["pi0"], tr["pi1"]; row = {"name": name, "rho": tr["rho"], "n_det": int(len(tim)), "n_imp": int(imp.sum())}
    t0 = time.time(); A1, _ = em(tim, typ, 3, T, 3.0, 6.0, iters=500); row["naive1"] = float(max(abs(np.linalg.eigvals(A1))))
    A2 = n2(tim, typ, imp, 3, T, 3.0, 6.0); row["naive2"] = float(max(abs(np.linalg.eigvals(A2)))); row["t_naive"] = round(time.time() - t0)
    t0 = time.time(); W = WhittleFlag(tim, typ, imp, 3, T, pi0, pi1, 3.0, 6.0); Ah, mu, sl = W.fit(starts=2)
    row["comparator"] = float(max(abs(np.linalg.eigvals(Ah)))); row["t_comp"] = round(time.time() - t0); row["conv"] = bool(W.best.success)
    row["A_hat"] = np.round(Ah, 4).tolist()
    print(json.dumps(row), flush=True)

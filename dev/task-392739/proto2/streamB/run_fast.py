"""Faster comparator settings (dt 1 d, 8 level bands, one start, L-BFGS stopping on ftol/gtol), validated on b11/b15
against the slow settings, then the remaining datasets in the requested order."""
import sys, json, time, numpy as np
from pathlib import Path
from em_hawkes import em
from naive_flag import n2
from whittle_flag import WhittleFlag
from scipy.optimize import minimize
B = Path("../bench_flag"); truth = json.loads((B / "truth.json").read_text())
def fast_fit(W):
    K = W.K; mu0 = np.maximum(W.rate[:K] / W.pi0, 1e-3)
    x0 = np.concatenate([np.log(np.full(K * K, 0.15)), np.log(mu0), np.full(W.nband, np.log(0.05))])
    r = minimize(W.nll, x0, method="L-BFGS-B", options={"maxiter": 4000, "maxfun": 80000, "ftol": 1e-10, "gtol": 1e-6})
    W.best = r; return W.unpack(r.x)
for name in sys.argv[1:]:
    tr = truth[name]; z = np.load(B / f"{name}.npz"); tim, typ, imp = z["time"], z["type"].astype(int), z["imported"].astype(int)
    T, pi0, pi1 = tr["T"], tr["pi0"], tr["pi1"]; row = {"name": name, "rho": tr["rho"], "n_det": int(len(tim)), "settings": "fast dt=1 nband=8 starts=1"}
    t0 = time.time(); W = WhittleFlag(tim, typ, imp, 3, T, pi0, pi1, 3.0, 6.0, dt=1.0, nband=8); Ah, mu, sl = fast_fit(W)
    row["comparator"] = float(max(abs(np.linalg.eigvals(Ah)))); row["t_comp"] = round(time.time() - t0); row["conv"] = bool(W.best.success)
    row["nfev"] = int(W.best.nfev); row["A_hat"] = np.round(Ah, 4).tolist()
    if name not in ("b11", "b15"):
        t0 = time.time(); A1, _ = em(tim, typ, 3, T, 3.0, 6.0, iters=500); row["naive1"] = float(max(abs(np.linalg.eigvals(A1))))
        A2 = n2(tim, typ, imp, 3, T, 3.0, 6.0); row["naive2"] = float(max(abs(np.linalg.eigvals(A2)))); row["t_naive"] = round(time.time() - t0)
    print(json.dumps(row), flush=True)

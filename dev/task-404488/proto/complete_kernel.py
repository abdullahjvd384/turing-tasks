"""Complete-information MLE of (B, c, gamma): true parents and liveness known, kernel estimated."""
import json
import sys

import os
import numpy as np
DATA = os.environ.get("DATA", "data")
from scipy.optimize import minimize

sys.path.insert(0, ".")
from gen import BENCH, D, lomax_cdf, legs_mean, LAT, CUT  # noqa: E402


def logg(s, c, g):
    x = np.clip(s - LAT, 0, CUT)
    z = 1 - (1 + CUT / c) ** (-g)
    return np.log(g / c) - (1 + g) * np.log1p(x / c) - np.log(z)


for name in sys.argv[1:]:
    spec = BENCH[name]
    z = np.load(f"{DATA}/{name}/latent.npz")
    tr = json.load(open(f"{DATA}/{name}/truth.json"))
    t, inst, par, sup, o = z["t"], z["inst"], z["parent"], z["sup"], z["order"]
    inv = np.empty_like(o); inv[o] = np.arange(o.size)
    par = np.where(par >= 0, inv[np.maximum(par, 0)], -1)
    T = spec["days"] * 86400.0
    ch = par >= 0
    N = np.zeros((D, D)); np.add.at(N, (inst[ch], inst[par[ch]]), 1)
    Bh = np.zeros((D, D)); cs = []; gs = []
    for j in range(D):
        sel = ch & (inst[par] == j) if False else ch.copy()
        sel[ch] = inst[par[ch]] == j
        lags = t[sel] - t[par[sel]]
        s = inst == j
        surv = np.minimum(sup[s], T) - t[s]
        f = lambda x: -(logg(lags, np.exp(x[0]), np.exp(x[1])).sum()
                        - lags.size * np.log(lomax_cdf(surv, np.exp(x[0]), np.exp(x[1])).sum()))
        best = None
        for c0 in (3, 8, 15):
            for g0 in (.45, .65, .85):
                r = minimize(f, np.log([c0, g0]), method="L-BFGS-B",
                             bounds=[(np.log(2), np.log(20)), (np.log(.4), np.log(.9))])
                if best is None or r.fun < best.fun:
                    best = r
        c, g = np.exp(best.x); cs.append(c); gs.append(g)
        Bh[:, j] = N[:, j] / lomax_cdf(surv, c, g).sum()
    M = legs_mean(spec["burst"]) * np.asarray(spec["burst"]["mix"]).T
    A = (np.eye(D) + M) @ Bh
    At = np.asarray(tr["branching_matrix"])
    q = [np.mean(1 - lomax_cdf(sup[inst == j] - t[inst == j], cs[j], gs[j])) for j in range(D)]
    print(f"{name}: c {np.round(cs, 2)} (true {spec['c']}) g {np.round(gs, 2)} (true {spec['g']})  maxAerr "
          f"{np.abs(A - At).max():.3f}  rho {max(abs(np.linalg.eigvals(A))) - tr['spectral_radius']:+.3f}  "
          f"q err {np.round(np.array(q) - tr['abandoned_share'], 3)}  n_children/j {N.sum(0)}")

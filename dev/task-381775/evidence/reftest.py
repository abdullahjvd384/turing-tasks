"""Reference variants on the n=1000 hidden_1-like replicates: grid 32 mode, grid 32 HMC mean, grid 40 mode."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys
import numpy as np
from scipy.linalg import cholesky
from scipy.optimize import minimize
sys.path.insert(0, "../provenance")
sys.path.insert(0, "../../../tasks/task-381775/solution")
import generate_data as G
import estimate as E


def fit(x, y, v, roads):
    J = E.JointModel(x, y, v, roads)
    th0 = np.array([np.log(v.var() + 1e-3), np.log(E.SITE / 10), np.log(0.3 * v.std() + 1e-3), 0.5])
    obj = lambda th: -J.laplace(th)[0]
    r = minimize(obj, th0, method="L-BFGS-B", bounds=[(-5, 3), (np.log(0.1), np.log(E.SITE)), (-6, 1), (-5, 5)],
                 options={"maxiter": 200, "eps": 1e-4})
    _, w = J.laplace(r.x)
    return J, r.x, w


def hmc_mean(J, th, w0, nsamp=600, burn=150, eps=0.35, nleap=10, seed=1):
    beta, tau = th[3], np.exp(th[2])
    Rinv, _, _ = J._correlation(np.exp(th[1]))
    Q = Rinv / np.exp(th[0])
    _, _, H = J.parts(w0, Q, beta, tau)
    C = cholesky(np.linalg.inv(H), lower=True)
    K = E.M * E.M
    rng = np.random.default_rng(seed)
    def fg(u):
        f, g, _ = J.parts(w0 + C @ u, Q, beta, tau, need_H=False)
        return f, C.T @ g
    u = np.zeros(w0.size); f, g = fg(u); out = []
    for it in range(nsamp + burn):
        p = rng.normal(size=u.size); un, pn = u.copy(), p + 0.5 * eps * g
        for l in range(nleap):
            un = un + eps * pn; fn, gn = fg(un)
            if l < nleap - 1:
                pn = pn + eps * gn
        pn = pn + 0.5 * eps * gn
        if np.log(rng.uniform()) < (fn - 0.5 * pn @ pn) - (f - 0.5 * p @ p):
            u, f, g = un, fn, gn
        if it >= burn:
            w = w0 + C @ u; out.append(w[K] + w[:K].mean())
    return float(np.mean(out))


if __name__ == "__main__":
  for rep in range(int(sys.argv[1]), int(sys.argv[2])):
      spec = dict(G.SPECS["hidden/hidden_1"]); spec["seed"] = [spec["seed"], 70000 + rep]; spec["n_target"] = 1000
      sim = G.simulate(spec)
      row = {"rep": rep}
      E.M = 32
      J, th, w = fit(sim["x"], sim["y"], sim["val"], sim["roads"])
      K = 32 * 32
      row["m32_mode"] = w[K] + w[:K].mean() - sim["truth"]
      row["m32_hmc"] = hmc_mean(J, th, w) - sim["truth"]
      E.M = 40
      J, th, w = fit(sim["x"], sim["y"], sim["val"], sim["roads"])
      K = 40 * 40
      row["m40_mode"] = w[K] + w[:K].mean() - sim["truth"]
      print(json.dumps(row), flush=True)

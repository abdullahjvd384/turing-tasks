"""Exceedance-fraction prototype: truth vs reference posterior expectation vs plug-in thresholding."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys
import numpy as np
from scipy.linalg import cholesky
from scipy.special import ndtr
sys.path.insert(0, "../provenance"); sys.path.insert(0, "../../../tasks/task-381775/solution")
import generate_data as G
import estimate as E
import estimators as V


def run(spec_name, rep, c=0.85):
    spec = dict(G.SPECS[spec_name]); spec["seed"] = [spec["seed"], 80000 + rep]
    rng = np.random.default_rng(spec["seed"])
    # replicate generate_data.simulate but keep the fine field
    S = G.field(rng, spec["sig2"], spec["phi"])
    sim = G.simulate(spec)
    t = spec["mu"] + c * np.sqrt(spec["sig2"])                      # action level
    Ffine = spec["mu"] + S
    truth = (Ffine > t).mean()
    x, y, v, roads = sim["x"], sim["y"], sim["val"], sim["roads"]
    # reference fit + final model
    J = E.JointModel(x, y, v, roads, E.M_FIT)
    from scipy.optimize import minimize
    th0 = np.array([np.log(v.var() + 1e-3), np.log(E.SITE / 10), np.log(0.3 * v.std() + 1e-3), 0.5])
    r = minimize(lambda th: -J.laplace(th)[0], th0, method="L-BFGS-B",
                 bounds=[(-5, 3), (np.log(0.1), np.log(E.SITE)), (-6, 1), (-5, 5)],
                 options={"maxiter": 200, "eps": 1e-4, "ftol": 1e-7})
    F = E.JointModel(x, y, v, roads, E.M_FINAL)
    _, w = F.laplace(r.x)
    K = F.m * F.m
    s2 = np.exp(r.x[0]); vw = s2 * F._correlation(np.exp(r.x[1]))[2]
    plug_mode = ((w[K] + w[:K]) > t).mean()
    # HMC samples of the field
    beta, tau = r.x[3], np.exp(r.x[2]); Q, _ = F.prior(r.x)
    _, _, H = F.parts(w, Q, beta, tau)
    C = cholesky(np.linalg.inv(H), lower=True)
    rs = np.random.default_rng(1)
    def fg(u):
        f, g, _ = F.parts(w + C @ u, Q, beta, tau, need_H=False); return f, C.T @ g
    u = np.zeros(w.size); f, g = fg(u); fr_cell, fr_point = [], []
    for it in range(750):
        p = rs.normal(size=u.size); un, pn = u.copy(), p + 0.175 * g
        for l in range(10):
            un = un + 0.35 * pn; fn, gn = fg(un)
            if l < 9: pn = pn + 0.35 * gn
        pn = pn + 0.175 * gn
        if np.log(rs.uniform()) < (fn - 0.5 * pn @ pn) - (f - 0.5 * p @ p):
            u, f, g = un, fn, gn
        if it >= 150:
            ww = w + C @ u; cell = ww[K] + ww[:K]
            fr_cell.append((cell > t).mean())
            fr_point.append(ndtr((cell - t) / np.sqrt(vw)).mean())
    # kriging plug-in (sampling ignored): threshold the kriged surface
    return dict(spec=spec_name, rep=rep, truth=truth, ref_point=np.mean(fr_point), ref_cell=np.mean(fr_cell),
                plug_mode=plug_mode)


if __name__ == "__main__":
    for rep in range(int(sys.argv[2]), int(sys.argv[3])):
        print(json.dumps(run(sys.argv[1], rep)), flush=True)

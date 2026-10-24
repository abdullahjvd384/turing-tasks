"""Profile-likelihood check of a scored change on one dataset (run only where two correct methods sat close to a gate).

The reference model (solution/estimate.py, whole stated class free) is fitted twice more with the scored change held
at truth - tol and truth + tol (quadratic penalty, increasing weight, warm start, exact gradients of both the
log-likelihood and the change). A held value is excluded by the data when its best log-likelihood is at least 3.0
units below the unconstrained maximum (the 2-df 95% threshold used by the reviewers, stricter than 1.92).
The held change is the prior-weighted one, sum_k w_k r_k(scheme) / sum_k w_k r_k(none) - 1; at the unconstrained
maximum it equals the estimator's posterior-weighted fleet average exactly (first-order condition of the weights).
usage: python3 profile_check.py <data dir> <key change_1|change_2> <truth> <tol>
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import estimate as E  # noqa: E402


def change_and_grad(model, th, b):
    """g = sum w r(b) / sum w r(0) - 1 and its gradient wrt th"""
    beta, dbeta, sig, slopes, c, w = model.unpack(th)
    rs, drs = [], []
    for bv in (np.zeros(E.X), b):
        V, p, Pm, dV, dp = model.stationary(th, bvec=bv)
        pis, dpis = model.stat_dist(Pm, dp)
        rs.append((pis * p).sum(1))
        drs.append(np.einsum("kxp,kx->kp", dpis, p) + np.einsum("kx,kxp->kp", pis, dp))
    (r0, r1), (dr0, dr1) = rs, drs
    A, B = w @ r1, w @ r0
    g = A / B - 1.0
    grad = np.zeros(model.ntheta)
    grad[:model.nstruct] = (w @ dr1 * B - A * (w @ dr0)) / B ** 2
    dA = w[1:] * (r1[1:] - A)
    dB = w[1:] * (r0[1:] - B)
    grad[model.nstruct:] = (dA * B - A * dB) / B ** 2
    return g, grad


def main(data_dir, key, truth, tol):
    x, d, prog, schemes = E.read(data_dir)
    model, th_hat, post = E.fit(x, d, prog)
    lik = E.Likelihood(model, x, d, prog)
    nll_hat = lik(th_hat)[0]
    s = schemes[int(key[-1]) - 1]
    b = E.bonus_vec(s["bonus_eur"], s["max_tread_mm"])
    g_hat, _ = change_and_grad(model, th_hat, b)
    out = {"dataset": os.path.basename(os.path.normpath(data_dir)), "key": key, "truth": truth, "tol": tol,
           "unconstrained": {"change": g_hat, "nll": nll_hat}}
    for side, target in (("minus", truth - tol), ("plus", truth + tol)):
        th = th_hat.copy()
        for mu in (1e3, 1e4, 1e5, 1e6, 1e7):
            def f(t):
                v, gr = lik(t)
                g, dg = change_and_grad(model, t, b)
                return v + 0.5 * mu * (g - target) ** 2, gr + mu * (g - target) * dg
            lik._V = None
            th = minimize(f, th, jac=True, method="L-BFGS-B",
                          options={"maxiter": 2000, "maxfun": 4000, "ftol": 1e-12, "gtol": 1e-6}).x
        lik._V = None
        nll = lik(th)[0]
        g, _ = change_and_grad(model, th, b)
        out[side] = {"held_at": target, "change_reached": g, "nll": nll, "loglik_deficit": nll - nll_hat}
    out["excluded_both_sides"] = bool(min(out["minus"]["loglik_deficit"], out["plus"]["loglik_deficit"]) >= 3.0)
    print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))

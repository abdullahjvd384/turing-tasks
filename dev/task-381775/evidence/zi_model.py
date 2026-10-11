"""Zero-inflated access model: the reference joint model plus unknown closed (unsampleable) areas.

The site is covered by an ma x ma grid of patches. Each patch is closed (no sampling possible) with
prior probability pi, independently; the closed/open state z_a is summed out analytically:
  patch with samples      : open for sure      -> log(1 - pi) + sum_c [N_c lin_c - e_c]
  patch without samples   : open or closed     -> log(pi + (1 - pi) exp(-E_a)),  E_a = sum_{c in a} e_c
The field S keeps its Gaussian prior everywhere, so in a closed patch it is inferred from its neighbours.
Newton uses the exact gradient and a positive-definite Hessian approximation (the mixture's positive
curvature term is dropped); the line search uses the exact objective.
"""
import os
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-381775" / "solution"))
import estimate as E  # noqa: E402


class ZIModel(E.JointModel):
    def __init__(self, x, y, v, roads, m, ma=20):
        super().__init__(x, y, v, roads, m)
        d = E.SITE / m
        g = (np.arange(m) + 0.5) * d
        gx, gy = np.meshgrid(g, g, indexing="ij")
        da = E.SITE / ma
        self.ma = ma
        self.pmap = (np.clip((gx.ravel() / da).astype(int), 0, ma - 1) * ma
                     + np.clip((gy.ravel() / da).astype(int), 0, ma - 1))
        Na = np.bincount(self.pmap, weights=self.N, minlength=ma * ma)
        self.empty = Na == 0                       # patches with no samples
        self.lpi = np.log(0.1)                     # log pi, set by the caller

    def parts(self, w, Q, beta, tau, need_H=True):
        K = self.m * self.m
        s, mu, al = w[:K], w[K], w[K + 1]
        lin = al + beta * s + (w[K + 2] * self.dist if self.nfe == 3 else 0.0)
        e = self.a * np.exp(np.minimum(lin, 50.0))
        ll, gi, hi = self._obs(mu + self.off + s[self.ci], tau)
        Gc = np.bincount(self.ci, weights=gi, minlength=K)
        Hc = np.bincount(self.ci, weights=hi, minlength=K)
        Qs = Q @ s
        pi = np.exp(self.lpi)
        Ea = np.bincount(self.pmap, weights=e, minlength=self.ma * self.ma)
        # per-patch open probability given the data (1 for patches with samples)
        lo = np.log1p(-pi) - Ea
        lmix = np.logaddexp(np.log(pi), lo)
        wopen = np.where(self.empty, np.exp(lo - lmix), 1.0)
        f_pp = (self.N * lin).sum() - np.where(self.empty, 0.0, Ea).sum() \
            + np.where(self.empty, lmix, np.log1p(-pi)).sum()
        f = ll.sum() + f_pp - 0.5 * s @ Qs
        ew = e * wopen[self.pmap]                   # expected count weighted by P(open)
        g = np.empty(K + self.nfe)
        g[:K] = Gc + beta * (self.N - ew) - Qs
        g[K] = Gc.sum()
        g[K + 1] = (self.N - ew).sum()
        if self.nfe == 3:
            g[K + 2] = ((self.N - ew) * self.dist).sum()
        if not need_H:
            return f, g, None
        H = np.zeros((K + self.nfe, K + self.nfe))
        H[:K, :K] = Q
        idx = np.arange(K)
        H[idx, idx] += beta ** 2 * ew + Hc
        H[:K, K] = H[K, :K] = Hc
        H[K, K] = Hc.sum()
        H[:K, K + 1] = H[K + 1, :K] = beta * ew
        H[K + 1, K + 1] = ew.sum()
        if self.nfe == 3:
            H[:K, K + 2] = H[K + 2, :K] = beta * ew * self.dist
            H[K + 1, K + 2] = H[K + 2, K + 1] = (ew * self.dist).sum()
            H[K + 2, K + 2] = (ew * self.dist ** 2).sum()
        return f, g, H


def zi_estimate(x, y, v, roads, level, m_fit=32):
    J = ZIModel(x, y, v, roads, m_fit)
    th0 = np.array([np.log(v.var() + 1e-3), np.log(E.SITE / 10), np.log(0.3 * v.std() + 1e-3), 0.5, np.log(0.1)])

    def obj(th):
        J.lpi = th[4]
        try:
            val, _ = J.laplace(th[:4])
            return -val if np.isfinite(val) else 1e12
        except np.linalg.LinAlgError:
            return 1e12
    r = minimize(obj, th0, method="L-BFGS-B",
                 bounds=[(-5, 3), (np.log(0.1), np.log(E.SITE)), (-6, 1), (-5, 5), (np.log(1e-3), np.log(0.6))],
                 options={"maxiter": 200, "eps": 1e-4, "ftol": 1e-7})
    J.lpi = r.x[4]
    _, w = J.laplace(r.x[:4])
    K = J.m * J.m
    cell = w[K] + w[:K]
    return {"site_mean": float(cell.mean()), "exceed_frac": float((cell > level).mean()),
            "th": [float(z) for z in r.x], "closed_patches_post": float((1 - np.where(J.empty, 1, 0)).sum())}

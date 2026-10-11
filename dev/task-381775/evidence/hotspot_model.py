"""Joint model + one hotspot term in the VALUES only (not in the sampling intensity).

values: Y_i = mu + S(x_i) + amp * h(x_i; c, r) + eps;  h = isotropic Gaussian bump exp(-|x - c|^2 / (2 r^2))
intensity: alpha + beta S + gamma d   (the crews did not target the hotspot)
latent w = (s on m x m, mu, alpha, gamma, amp); outer: (log sig2, log phi, log tau, beta, cx, cy, log r)
Target: mu + mean(s) + amp * mean over the site of h.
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

SITE = E.SITE
GF = 100                                       # fine grid for the bump's site average
AMP_VAR = 100.0                                # weak N(0, 10^2) prior on the bump amplitude
_gf = (np.arange(GF) + 0.5) * SITE / GF
_FX, _FY = np.meshgrid(_gf, _gf, indexing="ij")


def bump(x, y, c, r):
    return np.exp(-0.5 * ((x - c[0]) ** 2 + (y - c[1]) ** 2) / r ** 2)


class HotspotModel(E.JointModel):
    def __init__(self, x, y, v, roads, m):
        super().__init__(x, y, v, roads, m)
        self.x, self.y = x, y
        self.w = np.r_[self.w, 0.0]            # + amp
        self.hp = np.zeros(v.size)

    def set_bump(self, c, r):
        self.hp = bump(self.x, self.y, c, r)
        self.hbar = bump(_FX, _FY, c, r).mean()

    def parts(self, w, Q, beta, tau, need_H=True):
        K = self.m * self.m
        nf = self.nfe
        s, mu, al = w[:K], w[K], w[K + 1]
        amp = w[K + nf]
        lin = al + beta * s + (w[K + 2] * self.dist if nf == 3 else 0.0)
        e = self.a * np.exp(np.minimum(lin, 50.0))
        ll, gi, hi = self._obs(mu + self.off + s[self.ci] + amp * self.hp, tau)
        Gc = np.bincount(self.ci, weights=gi, minlength=K)
        Hc = np.bincount(self.ci, weights=hi, minlength=K)
        Qs = Q @ s
        f = ll.sum() + (self.N * lin).sum() - e.sum() - 0.5 * s @ Qs - 0.5 * amp * amp / AMP_VAR
        n = K + nf + 1
        g = np.empty(n)
        g[:K] = Gc + beta * (self.N - e) - Qs
        g[K] = Gc.sum()
        g[K + 1] = (self.N - e).sum()
        if nf == 3:
            g[K + 2] = ((self.N - e) * self.dist).sum()
        g[K + nf] = (gi * self.hp).sum() - amp / AMP_VAR
        if not need_H:
            return f, g, None
        H = np.zeros((n, n))
        H[:K, :K] = Q
        idx = np.arange(K)
        H[idx, idx] += beta ** 2 * e + Hc
        H[:K, K] = H[K, :K] = Hc
        H[K, K] = Hc.sum()
        H[:K, K + 1] = H[K + 1, :K] = beta * e
        H[K + 1, K + 1] = e.sum()
        if nf == 3:
            H[:K, K + 2] = H[K + 2, :K] = beta * e * self.dist
            H[K + 1, K + 2] = H[K + 2, K + 1] = (e * self.dist).sum()
            H[K + 2, K + 2] = (e * self.dist ** 2).sum()
        ja = K + nf
        Hha = np.bincount(self.ci, weights=hi * self.hp, minlength=K)
        H[:K, ja] = H[ja, :K] = Hha
        H[K, ja] = H[ja, K] = Hha.sum()
        H[ja, ja] = (hi * self.hp ** 2).sum() + 1.0 / AMP_VAR
        return f, g, H

    def estimate_value(self, w):
        K = self.m * self.m
        return w[K] + w[:K].mean() + w[K + self.nfe] * self.hbar


def _candidates(x, y, v, k=6, h=0.7):
    """local maxima of the kernel-smoothed values (where a hotspot would show up)."""
    g = (np.arange(40) + 0.5) * SITE / 40
    gx, gy = np.meshgrid(g, g, indexing="ij")
    P = np.c_[gx.ravel(), gy.ravel()]
    W = np.exp(-0.5 * ((P[:, None, 0] - x[None]) ** 2 + (P[:, None, 1] - y[None]) ** 2) / h ** 2)
    ws = W.sum(1)
    sm = np.where(ws > 1.0, (W @ v) / np.maximum(ws, 1e-9), -np.inf).reshape(40, 40)
    order = np.argsort(sm.ravel())[::-1]
    out = []
    for o in order:
        p = P[o]
        if all(np.hypot(*(p - q)) > 1.5 for q in out):
            out.append(p)
        if len(out) == k:
            break
    return out


def hotspot_estimate(x, y, v, roads, level, m=32):
    J = HotspotModel(x, y, v, roads, m)
    th0 = np.array([np.log(v.var() + 1e-3), np.log(SITE / 10), np.log(0.3 * v.std() + 1e-3), 0.5])
    # 1. stated-model fit with no bump (amp fixed at 0 via a far-away, tiny bump)
    J.set_bump(np.array([-50.0, -50.0]), 0.1)
    obj = lambda th: -J.laplace(th)[0]
    r0 = minimize(obj, th0, method="L-BFGS-B", bounds=[(-5, 3), (np.log(0.1), np.log(SITE)), (-6, 1), (-5, 5)],
                  options={"maxiter": 200, "eps": 1e-4, "ftol": 1e-7})
    # 2. scan candidate centres x radii at those hyperparameters
    best = (-np.inf, None, None)
    w_save = J.w.copy()
    for c in _candidates(x, y, v):
        for rr in (0.5, 0.8, 1.2):
            J.w = w_save.copy()
            J.set_bump(c, rr)
            val, _ = J.laplace(r0.x)
            if val > best[0]:
                best = (val, c, rr)
    # 3. refine everything
    J.w = w_save.copy()

    def obj2(t):
        J.set_bump(t[4:6], np.exp(t[6]))
        try:
            val, _ = J.laplace(t[:4])
            return -val if np.isfinite(val) else 1e12
        except np.linalg.LinAlgError:
            return 1e12
    t0 = np.r_[r0.x, best[1], np.log(best[2])]
    r = minimize(obj2, t0, method="L-BFGS-B",
                 bounds=[(-5, 3), (np.log(0.1), np.log(SITE)), (-6, 1), (-5, 5), (0, SITE), (0, SITE),
                         (np.log(0.2), np.log(3.0))],
                 options={"maxiter": 200, "eps": 1e-4, "ftol": 1e-7})
    J.set_bump(r.x[4:6], np.exp(r.x[6]))
    _, w = J.laplace(r.x[:4])
    K = J.m * J.m
    est_mean = J.estimate_value(w)
    # exceedance (plug-in on cells, bump at cell centres)
    d = SITE / J.m
    g = (np.arange(J.m) + 0.5) * d
    gx, gy = np.meshgrid(g, g, indexing="ij")
    cell = w[K] + w[:K] + w[K + J.nfe] * bump(gx.ravel(), gy.ravel(), r.x[4:6], np.exp(r.x[6]))
    return {"site_mean": float(est_mean), "exceed_frac": float((cell > level).mean()),
            "th": [float(z) for z in r.x], "amp": float(w[K + J.nfe])}

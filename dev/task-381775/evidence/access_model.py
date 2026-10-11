"""Joint model with an extra latent ACCESS field A (smooth Matern(1) GP on a coarse grid) in the sampling
intensity: log lambda = alpha + beta S + gamma d + A. Posterior mode; hyperparameters by Laplace.

latent w = (s on m x m, a on ma x ma, mu, alpha, gamma)
"""
import os
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-381775" / "solution"))
import estimate as E  # noqa: E402


def _corr(D, phi):
    K = D.shape[0]
    Lc = cholesky(E.matern1(D, 1.0, phi) + 1e-6 * np.eye(K), lower=True)
    Li = solve_triangular(Lc, np.eye(K), lower=True)
    return Li.T @ Li, 2.0 * np.log(np.diag(Lc)).sum()


class AccessModel:
    def __init__(self, x, y, v, roads, m=32, ma=16):
        self.m, self.ma = m, ma
        d = E.SITE / m
        K, Ka = m * m, ma * ma
        self.K, self.Ka = K, Ka
        self.a = d * d
        self.ci = np.clip((x / d).astype(int), 0, m - 1) * m + np.clip((y / d).astype(int), 0, m - 1)
        self.v = v
        self.N = np.bincount(self.ci, minlength=K).astype(float)
        g = (np.arange(m) + 0.5) * d
        gx, gy = np.meshgrid(g, g, indexing="ij")
        P = np.c_[gx.ravel(), gy.ravel()]
        self.D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
        da = E.SITE / ma
        self.cmap = np.clip((P[:, 0] / da).astype(int), 0, ma - 1) * ma + np.clip((P[:, 1] / da).astype(int), 0, ma - 1)
        ga = (np.arange(ma) + 0.5) * da
        ax, ay = np.meshgrid(ga, ga, indexing="ij")
        Pa = np.c_[ax.ravel(), ay.ravel()]
        self.Da = np.sqrt(((Pa[:, None, :] - Pa[None, :, :]) ** 2).sum(-1))
        self.dist = E.road_distance(P, roads) if roads else np.zeros(K)
        sub = (np.arange(6) + 0.5) / 6 * d
        sx, sy = np.meshgrid(sub, sub, indexing="ij")
        sp = np.c_[sx.ravel(), sy.ravel()]
        self.Dsub = np.sqrt(((sp[:, None, :] - sp[None, :, :]) ** 2).sum(-1))
        self.w = np.r_[np.zeros(K + Ka), v.mean(), np.log(v.size / E.SITE ** 2), 0.0]
        self._cs, self._ca = {}, {}

    def parts(self, w, QS, QA, beta, tau, off, need_H=True):
        K, Ka = self.K, self.Ka
        s, a = w[:K], w[K:K + Ka]
        mu, al, ga = w[K + Ka], w[K + Ka + 1], w[K + Ka + 2]
        lin = al + beta * s + ga * self.dist + a[self.cmap]
        e = self.a * np.exp(np.minimum(lin, 50.0))
        r = self.v - (mu + off + s[self.ci])
        Gc = np.bincount(self.ci, weights=r / tau ** 2, minlength=K)
        Hc = self.N / tau ** 2
        QSs, QAa = QS @ s, QA @ a
        f = (-0.5 * r @ r / tau ** 2 - self.v.size * np.log(tau) + (self.N * lin).sum() - e.sum()
             - 0.5 * s @ QSs - 0.5 * a @ QAa)
        Ne = self.N - e
        n = K + Ka + 3
        g = np.empty(n)
        g[:K] = Gc + beta * Ne - QSs
        g[K:K + Ka] = np.bincount(self.cmap, weights=Ne, minlength=Ka) - QAa
        g[K + Ka] = Gc.sum()
        g[K + Ka + 1] = Ne.sum()
        g[K + Ka + 2] = (Ne * self.dist).sum()
        if not need_H:
            return f, g, None
        H = np.zeros((n, n))
        iS, iA = np.arange(K), K + np.arange(Ka)
        H[:K, :K] = QS
        H[iS, iS] += beta ** 2 * e + Hc
        H[K:K + Ka, K:K + Ka] = QA
        H[iA, iA] += np.bincount(self.cmap, weights=e, minlength=Ka)
        H[iS, K + self.cmap] = beta * e
        H[K + self.cmap, iS] = beta * e
        jm, ja, jg = K + Ka, K + Ka + 1, K + Ka + 2
        H[:K, jm] = H[jm, :K] = Hc
        H[:K, ja] = H[ja, :K] = beta * e
        H[:K, jg] = H[jg, :K] = beta * e * self.dist
        ea = np.bincount(self.cmap, weights=e, minlength=Ka)
        eda = np.bincount(self.cmap, weights=e * self.dist, minlength=Ka)
        H[K:K + Ka, ja] = H[ja, K:K + Ka] = ea
        H[K:K + Ka, jg] = H[jg, K:K + Ka] = eda
        H[jm, jm] = Hc.sum()
        H[ja, ja] = e.sum()
        H[ja, jg] = H[jg, ja] = (e * self.dist).sum()
        H[jg, jg] = (e * self.dist ** 2).sum()
        return f, g, H

    def laplace(self, th):
        ls2, lphi, ltau, beta, lsa, lphia = th
        s2, phi, tau, sa2, phia = np.exp(ls2), np.exp(lphi), np.exp(ltau), np.exp(lsa), np.exp(lphia)
        if phi not in self._cs:
            self._cs = {phi: _corr(self.D, phi) + (1.0 - E.matern1(self.Dsub, 1.0, phi).mean(),)}
        if phia not in self._ca:
            self._ca = {phia: _corr(self.Da, phia)}
        RS, ldS, vw = self._cs[phi]
        RA, ldA = self._ca[phia]
        QS, QA = RS / s2, RA / sa2
        logdetQ = -ldS - self.K * ls2 - ldA - self.Ka * lsa
        off = beta * s2 * vw
        w = self.w.copy()
        f, g, H = self.parts(w, QS, QA, beta, tau, off)
        for _ in range(60):
            step = cho_solve(cho_factor(H, lower=True), g)
            t = 1.0
            while t > 1e-8:
                fn, _, _ = self.parts(w + t * step, QS, QA, beta, tau, off, need_H=False)
                if fn >= f - 1e-10:
                    break
                t *= 0.5
            w = w + t * step
            f, g, H = self.parts(w, QS, QA, beta, tau, off)
            if np.max(np.abs(t * step)) < 1e-8:
                break
        self.w = w
        return f + 0.5 * logdetQ - np.log(np.diag(cholesky(H, lower=True))).sum(), w


def site_mean_access(x, y, v, roads, level):
    J = AccessModel(x, y, v, roads)
    th0 = np.array([np.log(v.var() + 1e-3), 0.0, np.log(0.3 * v.std() + 1e-3), 0.5, np.log(0.5), np.log(1.5)])

    def obj(th):
        try:
            val, _ = J.laplace(th)
            return -val if np.isfinite(val) else 1e12
        except np.linalg.LinAlgError:
            return 1e12
    r = minimize(obj, th0, method="L-BFGS-B",
                 bounds=[(-5, 3), (np.log(0.1), np.log(10)), (-6, 1), (-5, 5), (-6, 2), (np.log(0.3), np.log(10))],
                 options={"maxiter": 200, "eps": 1e-4, "ftol": 1e-7})
    _, w = J.laplace(r.x)
    K = J.K
    cell = w[K + J.Ka] + w[:K]
    return {"site_mean": float(cell.mean()), "exceed_frac": float((cell > level).mean()), "th": r.x.tolist()}

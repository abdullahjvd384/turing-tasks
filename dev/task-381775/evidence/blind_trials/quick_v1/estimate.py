#!/usr/bin/env python3
"""Site-mean estimator under preferential sampling.

Joint model (Diggle, Menezes & Su 2010 style), discretised on a regular grid:
  S on grid ~ GP(0, Matern nu=1 (sigma2, phi))
  sample locations: Poisson counts per cell with intensity exp(alpha + beta*S + gamma*d)
  measurements: Y_i ~ N(mu + S_cell(i), tau2)
Hyperparameters (mu, alpha, beta, gamma, sigma2, phi, tau2) are fitted by maximising the
Laplace-approximated marginal likelihood; site_mean = mu + mean of posterior mode of S.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.special import k1
from scipy.optimize import minimize

L_SITE = 10.0
NG = 24


def seg_dist(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    t = np.clip(((px - x1) * dx + (py - y1) * dy) / max(l2, 1e-12), 0.0, 1.0)
    return np.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def road_dist(px, py, roads):
    d = np.full(px.shape, np.inf)
    for _, g in roads.groupby("road_id"):
        g = g.sort_values("vertex")
        xs, ys = g["x_km"].to_numpy(), g["y_km"].to_numpy()
        for k in range(len(xs) - 1):
            d = np.minimum(d, seg_dist(px, py, xs[k], ys[k], xs[k + 1], ys[k + 1]))
    return d


class Model:
    def __init__(self, samples, roads, ng=NG):
        self.ng = ng
        h = L_SITE / ng
        self.area = h * h
        c = (np.arange(ng) + 0.5) * h
        gx, gy = np.meshgrid(c, c, indexing="ij")
        self.gx, self.gy = gx.ravel(), gy.ravel()
        self.m = ng * ng
        self.dgrid = road_dist(self.gx, self.gy, roads)
        x = samples["x_km"].to_numpy()
        y = samples["y_km"].to_numpy()
        self.Y = samples["log_conc"].to_numpy()
        self.n = len(self.Y)
        self.dpts_sum = road_dist(x, y, roads).sum()
        ix = np.clip((x / h).astype(int), 0, ng - 1)
        iy = np.clip((y / h).astype(int), 0, ng - 1)
        self.cell = ix * ng + iy
        self.N = np.bincount(self.cell, minlength=self.m).astype(float)
        self.ysum = np.bincount(self.cell, weights=self.Y, minlength=self.m)
        self.H = np.hypot(self.gx[:, None] - self.gx[None, :], self.gy[:, None] - self.gy[None, :])
        self.u = np.zeros(self.m)
        self._cache = {}

    def chol(self, sigma2, phi):
        if phi not in self._cache:
            r = self.H / phi
            with np.errstate(invalid="ignore", divide="ignore"):
                C = r * k1(r)
            C[self.H == 0] = 1.0
            C[np.diag_indices(self.m)] += 1e-6
            self._cache = {phi: np.linalg.cholesky(C)}
        return np.sqrt(sigma2) * self._cache[phi]

    def laplace(self, th, return_S=False):
        mu, alpha, beta, gamma, lsig2, lphi, ltau2 = th
        sigma2, phi, tau2 = np.exp(lsig2), np.exp(lphi), np.exp(ltau2)
        Lc = self.chol(sigma2, phi)
        u = self.u.copy()
        base = alpha + gamma * self.dgrid
        a = self.area
        for it in range(50):
            S = Lc @ u
            lam = a * np.exp(base + beta * S)
            r = self.ysum - self.N * (mu + S)
            gS = beta * (self.N - lam) + r / tau2
            g = u - Lc.T @ gS
            if np.max(np.abs(g)) < 1e-6:
                break
            w = beta * beta * lam + self.N / tau2
            Hm = np.eye(self.m) + Lc.T @ (w[:, None] * Lc)
            step = np.linalg.solve(Hm, g)
            obj0 = self._negpost(u, Lc, base, beta, mu, tau2)
            t = 1.0
            while t > 1e-3:
                un = u - t * step
                if self._negpost(un, Lc, base, beta, mu, tau2) <= obj0 + 1e-9 * (1 + abs(obj0)):
                    break
                t *= 0.5
            u = un
        self.nit = it
        S = Lc @ u
        lam = a * np.exp(base + beta * S)
        w = beta * beta * lam + self.N / tau2
        Hm = np.eye(self.m) + Lc.T @ (w[:, None] * Lc)
        logdetH = 2 * np.sum(np.log(np.diag(np.linalg.cholesky(Hm))))
        self.u = u
        resid = self.Y - mu - S[self.cell]
        ll = (-0.5 * np.sum(resid ** 2) / tau2 - 0.5 * self.n * np.log(2 * np.pi * tau2)
              + self.n * alpha + gamma * self.dpts_sum + beta * np.sum(self.N * S) - lam.sum())
        lm = ll - 0.5 * u @ u - 0.5 * logdetH
        if return_S:
            return lm, S
        return lm

    def _negpost(self, u, Lc, base, beta, mu, tau2):
        S = Lc @ u
        lam = self.area * np.exp(base + beta * S)
        r = self.Y - mu - S[self.cell]
        return 0.5 * u @ u + 0.5 * r @ r / tau2 - beta * np.sum(self.N * S) + lam.sum()


def estimate(data_dir):
    samples = pd.read_csv(f"{data_dir}/samples.csv")
    roads = pd.read_csv(f"{data_dir}/roads.csv")
    M = Model(samples, roads)
    Y = M.Y
    v = np.var(Y)
    th0 = np.array([Y.mean(), np.log(M.n / 100.0), 0.0, 0.0, np.log(0.7 * v), np.log(1.0), np.log(0.3 * v)])

    def f(th):
        try:
            val = -M.laplace(th)
        except Exception:
            return 1e10
        if not np.isfinite(val):
            return 1e10
        return val

    bounds = [(None, None), (None, None), (-5, 5), (-5, 5),
              (np.log(1e-3), np.log(50)), (np.log(0.05), np.log(8.0)), (np.log(1e-4), np.log(20))]
    res = minimize(f, th0, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 200, "eps": 1e-5})
    th = res.x
    _, S = M.laplace(th, return_S=True)
    sm = th[0] + S.mean()
    return float(sm), th, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    sm, th, res = estimate(a.data_dir)
    with open(a.output, "w") as fh:
        json.dump({"site_mean": sm}, fh)
    if a.verbose:
        print("site_mean", sm, "params", np.round(th, 4), "nfev", res.nfev,
              "time", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()

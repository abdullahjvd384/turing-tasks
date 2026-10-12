#!/usr/bin/env python3
"""Joint (preferential-sampling) model fit by Laplace approximation on a grid.

Latent F = mu + S on a regular grid, prior covariance Matern(nu=1) + v*11' (flat mean).
Data: cell counts ~ Poisson(A exp(a0 + beta F + gamma d)), measurements ~ N(F_cell, tau^2).
Hyperparameters (sigma2, phi, tau, a0, beta, gamma) maximise the Laplace marginal likelihood.
"""
import argparse
import json
import os
import sys
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"  # multi-threaded BLAS is slower on small dense problems under load

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import kv, ndtr

L_SITE = 10.0
VMEAN = 100.0


def road_dist(px, py, roads):
    d2 = np.full(px.shape, np.inf)
    for _, g in roads.groupby("road_id"):
        g = g.sort_values("vertex")
        X = g["x_km"].to_numpy(float)
        Y = g["y_km"].to_numpy(float)
        if len(X) == 1:
            d2 = np.minimum(d2, (px - X[0]) ** 2 + (py - Y[0]) ** 2)
        for k in range(len(X) - 1):
            ax, ay, bx, by = X[k], Y[k], X[k + 1], Y[k + 1]
            vx, vy = bx - ax, by - ay
            L2 = vx * vx + vy * vy
            if L2 <= 0:
                t = np.zeros_like(px)
            else:
                t = np.clip(((px - ax) * vx + (py - ay) * vy) / L2, 0.0, 1.0)
            d2 = np.minimum(d2, (px - ax - t * vx) ** 2 + (py - ay - t * vy) ** 2)
    return np.sqrt(d2)


class Grid:
    def __init__(self, m, sx, sy, y, roads):
        self.m = m
        self.h = L_SITE / m
        self.A = self.h * self.h
        c = (np.arange(m) + 0.5) * self.h
        gx, gy = np.meshgrid(c, c, indexing="ij")
        self.gx, self.gy = gx.ravel(), gy.ravel()
        ix = np.clip((sx / self.h).astype(int), 0, m - 1)
        iy = np.clip((sy / self.h).astype(int), 0, m - 1)
        cell = ix * m + iy
        M = m * m
        self.n = np.bincount(cell, minlength=M).astype(float)
        self.sy = np.bincount(cell, weights=y, minlength=M)
        self.syy = float(np.sum(y * y))
        self.N = float(len(y))
        # road distance averaged over a 3x3 sub-grid of each cell
        offs = (np.arange(3) + 0.5) / 3.0 - 0.5
        d = np.zeros(M)
        for ox in offs:
            for oy in offs:
                d += road_dist(self.gx + ox * self.h, self.gy + oy * self.h, roads)
        self.d = d / 9.0
        ii = np.arange(m)
        gi, gj = np.meshgrid(ii, ii, indexing="ij")
        gi, gj = gi.ravel(), gj.ravel()
        self.k2 = (gi[:, None] - gi[None, :]) ** 2 + (gj[:, None] - gj[None, :]) ** 2
        self.kmax = int(self.k2.max())

    def cov(self, sigma2, phi):
        u = np.sqrt(np.arange(self.kmax + 1, dtype=float)) * self.h / phi
        tab = np.empty_like(u)
        tab[0] = 1.0
        uu = np.minimum(u[1:], 600.0)
        tab[1:] = uu * kv(1, uu)
        K = sigma2 * tab[self.k2]
        K += VMEAN
        K[np.diag_indices_from(K)] += 1e-8 * sigma2
        return K


def loglik(g, f, tau2, a0, beta, gam):
    eta = np.minimum(a0 + beta * f + gam * g.d, 50.0)
    lam = g.A * np.exp(eta)
    lp = np.sum(g.n * eta) - np.sum(lam)
    lg = -0.5 * g.N * np.log(2 * np.pi * tau2) - 0.5 * (g.syy - 2 * np.sum(f * g.sy) + np.sum(g.n * f * f)) / tau2
    return lp + lg, lam


def laplace(g, K, tau2, a0, beta, gam, a_init=None, want_post=False, maxit=60):
    M = K.shape[0]
    a = np.zeros(M) if a_init is None else a_init.copy()
    f = K @ a

    def psi(a_, f_):
        ll, lam_ = loglik(g, f_, tau2, a0, beta, gam)
        return -0.5 * a_ @ f_ + ll, lam_

    obj, lam = psi(a, f)
    if not np.isfinite(obj):
        a = np.zeros(M)
        f = K @ a
        obj, lam = psi(a, f)
    L = None
    sW = None
    for _ in range(maxit):
        W = beta * beta * lam + g.n / tau2
        grad = beta * (g.n - lam) + (g.sy - g.n * f) / tau2
        sW = np.sqrt(W)
        B = K * sW[:, None]
        B *= sW[None, :]
        B[np.diag_indices_from(B)] += 1.0
        L = cho_factor(B, lower=True, overwrite_a=True, check_finite=False)
        b = W * f + grad
        a_new = b - sW * cho_solve(L, sW * (K @ b), check_finite=False)
        da = a_new - a
        step = 1.0
        ok = False
        while step > 1e-6:
            a_t = a + step * da
            f_t = K @ a_t
            obj_t, lam_t = psi(a_t, f_t)
            if np.isfinite(obj_t) and obj_t >= obj - 1e-10:
                ok = True
                break
            step *= 0.5
        if not ok:
            break
        gain = obj_t - obj
        a, f, obj, lam = a_t, f_t, obj_t, lam_t
        if gain < 1e-8 and step == 1.0:
            break
    # determinant at the mode
    W = beta * beta * lam + g.n / tau2
    sW = np.sqrt(W)
    B = K * sW[:, None]
    B *= sW[None, :]
    B[np.diag_indices_from(B)] += 1.0
    Lc = np.linalg.cholesky(B)
    logml = obj - np.sum(np.log(np.diag(Lc)))
    if not want_post:
        return logml, a, f, None
    V = solve_triangular(Lc, sW[:, None] * K, lower=True, check_finite=False, overwrite_b=True)
    var = np.diag(K) - np.einsum("ij,ij->j", V, V)
    return logml, a, f, np.maximum(var, 1e-12)


def unpack(th):
    return np.exp(th[0]), np.exp(th[1]), np.exp(2 * th[2]), th[3], th[4], th[5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--mfit", type=int, default=32)
    ap.add_argument("--mfit2", type=int, default=40)
    ap.add_argument("--mfinal", type=int, default=56)
    args = ap.parse_args()
    t0 = time.time()

    s = pd.read_csv(os.path.join(args.data_dir, "samples.csv"))
    roads = pd.read_csv(os.path.join(args.data_dir, "roads.csv"))
    with open(os.path.join(args.data_dir, "site.json")) as fh:
        tlev = float(json.load(fh)["log_action_level"])
    sx = s["x_km"].to_numpy(float)
    sy = s["y_km"].to_numpy(float)
    yraw = s["log_conc"].to_numpy(float)
    ybar = float(np.mean(yraw))
    y = yraw - ybar
    N = len(y)
    fallback = {"site_mean": ybar, "exceed_frac": float(np.clip(np.mean(yraw > tlev), 0, 1))}

    def write(res):
        with open(args.output, "w") as fh:
            json.dump(res, fh)

    write(fallback)  # safety net in case of a later failure
    try:
        g = Grid(args.mfit, sx, sy, y, roads)
        vy = float(np.var(y))
        lo = np.array([np.log(vy * 0.02), np.log(0.15), np.log(np.sqrt(vy) * 0.01), -30.0, -8.0, -6.0])
        hi = np.array([np.log(vy * 50.0), np.log(12.0), np.log(np.sqrt(vy) * 2.0), 30.0, 8.0, 6.0])
        state = {"best": -np.inf, "abest": None, "gbest": -np.inf, "thbest": None}

        gs = {"g": g, "deadline": 330.0}

        def nll(th):
            g = gs["g"]
            if time.time() - t0 > gs["deadline"]:
                raise TimeoutError
            thc = np.clip(th, lo, hi)
            pen = 1e3 * float(np.sum((np.asarray(th) - thc) ** 2))
            sigma2, phi, tau2, a0, beta, gam = unpack(thc)
            try:
                K = g.cov(sigma2, phi)
                ml, a, _, _ = laplace(g, K, tau2, a0, beta, gam, a_init=state["abest"])
            except Exception:
                return 1e12
            if not np.isfinite(ml):
                return 1e12
            if ml > state["gbest"]:
                state["gbest"] = ml
                state["abest"] = a
                state["thbest"] = np.array(thc, float)
            return -ml + pen

        # start: Poisson regression of the cell counts on road distance (beta = 0)
        a0s, g0s = np.log(N / 100.0), 0.0
        for _ in range(50):
            lam = g.A * np.exp(a0s + g0s * g.d)
            r1 = np.array([np.sum(g.n - lam), np.sum((g.n - lam) * g.d)])
            H = np.array([[np.sum(lam), np.sum(lam * g.d)], [np.sum(lam * g.d), np.sum(lam * g.d ** 2)]])
            st = np.linalg.solve(H, r1)
            a0s += st[0]
            g0s += st[1]
            if np.max(np.abs(st)) < 1e-8:
                break
        th0 = np.array([np.log(vy), 0.0, np.log(np.sqrt(vy) * 0.3), a0s, 0.5, float(np.clip(g0s, -4, 4))])
        simplex = np.vstack([th0] + [th0 + 0.35 * np.eye(6)[i] for i in range(6)])
        try:
            r = minimize(nll, th0, method="Nelder-Mead",
                         options={"initial_simplex": simplex, "maxfev": 380, "xatol": 2e-3, "fatol": 2e-3, "adaptive": True})
            sys.stderr.write("NM: nll=%.3f nfev=%d t=%.1fs\n" % (r.fun, r.nfev, time.time() - t0))
        except TimeoutError:
            sys.stderr.write("optimiser stopped by time guard\n")
        th = state["thbest"]
        # refinement of the hyperparameters on a finer grid, as far as time allows
        if time.time() - t0 < 230 and args.mfit2 > args.mfit:
            th1 = th.copy()
            try:
                gs["g"] = Grid(args.mfit2, sx, sy, y, roads)
                gs["deadline"] = 370.0
                state.update({"gbest": -np.inf, "abest": None, "thbest": None})
                r = minimize(nll, th1, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                             options={"maxiter": 30, "maxfun": 300, "ftol": 1e-9, "eps": 1e-4})
                sys.stderr.write("refine: nll=%.3f nfev=%d t=%.1fs\n" % (r.fun, r.nfev, time.time() - t0))
            except TimeoutError:
                sys.stderr.write("refinement stopped by time guard\n")
            except Exception as e:
                sys.stderr.write("refinement failed %r\n" % (e,))
            th = state["thbest"] if state["thbest"] is not None else th1
        sigma2, phi, tau2, a0, beta, gam = unpack(th)
        sys.stderr.write("fit %.1fs: sigma2=%.3f phi=%.3f tau=%.3f a0=%.3f beta=%.3f gamma=%.3f nll=%.2f\n" % (
            time.time() - t0, sigma2, phi, np.sqrt(tau2), a0, beta, gam, -state["gbest"]))

        m2 = args.mfinal if time.time() - t0 < 400 else args.mfit
        g2 = Grid(m2, sx, sy, y, roads)
        K2 = g2.cov(sigma2, phi)
        _, _, f, var = laplace(g2, K2, tau2, a0, beta, gam, want_post=True)
        site_mean = float(np.mean(f) + ybar)
        exceed = float(np.mean(ndtr((f + ybar - tlev) / np.sqrt(var))))
        if np.isfinite(site_mean) and np.isfinite(exceed):
            write({"site_mean": site_mean, "exceed_frac": float(min(1.0, max(0.0, exceed)))})
        sys.stderr.write("done %.1fs: naive mean=%.3f naive exc=%.3f -> %.4f %.4f\n" % (
            time.time() - t0, fallback["site_mean"], fallback["exceed_frac"], site_mean, exceed))
    except Exception as e:  # keep the fallback output
        sys.stderr.write("estimation failed, fallback written: %r\n" % (e,))


if __name__ == "__main__":
    main()

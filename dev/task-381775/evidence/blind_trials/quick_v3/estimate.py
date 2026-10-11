#!/usr/bin/env python3
"""Preferential-sampling geostatistics estimator.

Joint latent Gaussian model on a regular grid (SPDE/GMRF representation of the
Matern nu=1 field), with
  * Gaussian measurements  Y_i = mu + S(x_i) + eps_i          (bilinear interpolation)
  * Poisson-process sample locations, intensity exp(alpha + beta S + gamma d)
Fixed effects (mu, alpha, gamma) are part of the latent vector; hyperparameters
(sigma, phi, tau, beta) are chosen by maximising the Laplace-approximated
marginal likelihood. Outputs come from the Gaussian approximation of the
posterior of the field over the site.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.sparse.linalg import splu
from scipy.special import ndtr

SITE = 10.0


def seg_dist(px, py, roads):
    d = np.full(px.shape, np.inf)
    for _, g in roads.groupby("road_id"):
        g = g.sort_values("vertex")
        xs, ys = g["x_km"].to_numpy(), g["y_km"].to_numpy()
        for k in range(len(xs) - 1):
            ax, ay, bx, by = xs[k], ys[k], xs[k + 1], ys[k + 1]
            vx, vy = bx - ax, by - ay
            L2 = vx * vx + vy * vy
            t = np.clip(((px - ax) * vx + (py - ay) * vy) / max(L2, 1e-12), 0, 1)
            dx, dy = px - (ax + t * vx), py - (ay + t * vy)
            d = np.minimum(d, np.sqrt(dx * dx + dy * dy))
    return d


class Model:
    def __init__(self, df, roads, h=0.2, pad=2.4, nsub=4):
        self.h = h
        ni = int(round(SITE / h))
        npad = int(round(pad / h))
        m = ni + 2 * npad
        self.m, self.ni, self.npad = m, ni, npad
        n = m * m
        self.n = n
        # node coordinates (cell centres)
        c = (np.arange(m) + 0.5) * h - npad * h
        self.c = c
        # Neumann Laplacian (positive semidefinite) on m x m grid
        e = np.ones(m)
        D = sp.diags([-e[:-1], 2 * e, -e[:-1]], [-1, 0, 1]).tolil()
        D[0, 0] = 1
        D[m - 1, m - 1] = 1
        D = D.tocsr() / h**2
        I = sp.identity(m, format="csr")
        self.L = (sp.kron(I, D) + sp.kron(D, I)).tocsc()
        lam1 = (4 / h**2) * np.sin(np.pi * np.arange(m) / (2 * m)) ** 2
        self.lam = (lam1[:, None] + lam1[None, :]).ravel()
        # interior cells (index = iy*m + ix)
        ii = np.arange(npad, npad + ni)
        IY, IX = np.meshgrid(ii, ii, indexing="ij")
        self.interior = (IY * m + IX).ravel()
        # observations
        x, y = df["x_km"].to_numpy(), df["y_km"].to_numpy()
        self.Y = df["log_conc"].to_numpy()
        self.N = len(self.Y)
        fx = (x - c[0]) / h
        fy = (y - c[0]) / h
        ix0 = np.clip(np.floor(fx).astype(int), 0, m - 2)
        iy0 = np.clip(np.floor(fy).astype(int), 0, m - 2)
        wx = fx - ix0
        wy = fy - iy0
        rows = np.repeat(np.arange(self.N), 4)
        cols = np.stack([iy0 * m + ix0, iy0 * m + ix0 + 1,
                         (iy0 + 1) * m + ix0, (iy0 + 1) * m + ix0 + 1], 1).ravel()
        vals = np.stack([(1 - wx) * (1 - wy), wx * (1 - wy),
                         (1 - wx) * wy, wx * wy], 1).ravel()
        self.A = sp.csr_matrix((vals, (rows, cols)), shape=(self.N, n))
        self.AtA = (self.A.T @ self.A).tocsc()
        self.At1 = np.asarray(self.A.T @ np.ones(self.N)).ravel()
        self.AtY = self.A.T @ self.Y
        self.dobs = seg_dist(x, y, roads)
        # sub-cell distances for the intensity integral over each interior cell
        off = ((np.arange(nsub) + 0.5) / nsub - 0.5) * h
        cx = c[IX.ravel()]
        cy = c[IY.ravel()]
        SX = cx[:, None, None] + off[None, None, :]
        SY = cy[:, None, None] + off[None, :, None]
        SX = np.broadcast_to(SX, (len(cx), nsub, nsub)).reshape(len(cx), -1)
        SY = np.broadcast_to(SY, (len(cx), nsub, nsub)).reshape(len(cx), -1)
        self.dsub = seg_dist(SX.ravel(), SY.ravel(), roads).reshape(SX.shape)
        self.subarea = h * h / nsub**2
        self.nf = 3  # mu, alpha, gamma
        self.zprev = None
        self.prior_prec = 1e-4

    def Q(self, sigma, phi):
        kap2 = 1.0 / phi**2
        K = (kap2 * sp.identity(self.n, format="csc") + self.L)
        cst = self.h**2 / (4 * np.pi * sigma**2 * kap2)
        Q = (cst * (K @ K)).tocsc()
        logdetQ = self.n * np.log(cst) + 2 * np.sum(np.log(kap2 + self.lam))
        return Q, logdetQ

    def pp_terms(self, S, alpha, beta, gamma):
        Sc = S[self.interior]
        eg = np.exp(gamma * self.dsub) * self.subarea
        E0 = eg.sum(1)
        E1 = (eg * self.dsub).sum(1)
        E2 = (eg * self.dsub**2).sum(1)
        b = np.exp(alpha + beta * Sc)
        return b, E0, E1, E2

    def negpost(self, z, Q, tau, beta):
        n = self.n
        S, mu, alpha, gamma = z[:n], z[n], z[n + 1], z[n + 2]
        r = self.Y - mu - self.A @ S
        b, E0, _, _ = self.pp_terms(S, alpha, beta, gamma)
        f = 0.5 * S @ (Q @ S) + 0.5 * r @ r / tau**2
        f += -(self.N * alpha + beta * (self.At1 @ S) + gamma * self.dobs.sum()) + np.sum(b * E0)
        f += 0.5 * self.prior_prec * (mu**2 + alpha**2 + gamma**2)
        return f

    def grad_hess(self, z, Q, tau, beta):
        n = self.n
        S, mu, alpha, gamma = z[:n], z[n], z[n + 1], z[n + 2]
        r = self.Y - mu - self.A @ S
        b, E0, E1, E2 = self.pp_terms(S, alpha, beta, gamma)
        Lam = b * E0
        g = np.zeros(n + 3)
        gS = Q @ S - (self.A.T @ r) / tau**2 - beta * self.At1
        gS[self.interior] += beta * Lam
        g[:n] = gS
        g[n] = -r.sum() / tau**2 + self.prior_prec * mu
        g[n + 1] = -self.N + Lam.sum() + self.prior_prec * alpha
        g[n + 2] = -self.dobs.sum() + np.sum(b * E1) + self.prior_prec * gamma
        # Hessian
        dS = np.zeros(n)
        dS[self.interior] = beta**2 * Lam
        HSS = Q + self.AtA / tau**2 + sp.diags(dS)
        colmu = self.At1 / tau**2
        colal = np.zeros(n)
        colal[self.interior] = beta * Lam
        colga = np.zeros(n)
        colga[self.interior] = beta * b * E1
        B = sp.csc_matrix(np.stack([colmu, colal, colga], 1))
        C = np.array([
            [self.N / tau**2 + self.prior_prec, 0, 0],
            [0, Lam.sum() + self.prior_prec, np.sum(b * E1)],
            [0, np.sum(b * E1), np.sum(b * E2) + self.prior_prec],
        ])
        H = sp.bmat([[HSS, B], [B.T, sp.csc_matrix(C)]], format="csc")
        return g, H

    def mode(self, theta, z0=None, maxit=50):
        sigma, phi, tau, beta = np.exp(theta[0]), np.exp(theta[1]), np.exp(theta[2]), theta[3]
        Q, logdetQ = self.Q(sigma, phi)
        if z0 is None:
            z = np.zeros(self.n + 3)
            z[self.n] = self.Y.mean()
            z[self.n + 1] = np.log(self.N / SITE**2)
        else:
            z = z0.copy()
        f = self.negpost(z, Q, tau, beta)
        lu = None
        for it in range(maxit):
            g, H = self.grad_hess(z, Q, tau, beta)
            lu = splu(H, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                      options=dict(SymmetricMode=True))
            step = lu.solve(g)
            dec = g @ step
            t = 1.0
            while True:
                zn = z - t * step
                fn = self.negpost(zn, Q, tau, beta)
                if fn <= f + 1e-4 * t * (-dec) or t < 1e-6:
                    break
                t *= 0.5
            z, f = zn, fn
            if dec < 1e-8:
                break
        g, H = self.grad_hess(z, Q, tau, beta)
        lu = splu(H, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                  options=dict(SymmetricMode=True))
        logdetH = np.sum(np.log(np.abs(lu.U.diagonal())))
        # Laplace log marginal likelihood (constants dropped)
        ll = -f - 0.5 * logdetH + 0.5 * logdetQ - self.N * np.log(tau)
        return z, ll, H

    def objective(self, theta):
        try:
            z, ll, _ = self.mode(theta, self.zprev)
        except Exception:
            return 1e12
        if not np.isfinite(ll):
            return 1e12
        self.zprev = z
        return -ll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--h", type=float, default=0.2)
    args = ap.parse_args()
    t0 = time.time()
    df = pd.read_csv(f"{args.data_dir}/samples.csv")
    roads = pd.read_csv(f"{args.data_dir}/roads.csv")
    with open(f"{args.data_dir}/site.json") as fh:
        t_act = float(json.load(fh)["log_action_level"])

    M = Model(df, roads, h=args.h)
    vy = np.var(df["log_conc"].to_numpy())
    theta0 = np.array([np.log(np.sqrt(0.8 * vy)), np.log(1.0), np.log(np.sqrt(0.2 * vy)), 0.3])
    simplex = np.vstack([theta0] + [theta0 + np.eye(4)[k] * st
                                    for k, st in enumerate([0.3, 0.4, 0.3, 0.4])])
    res = minimize(M.objective, theta0, method="Nelder-Mead",
                   options=dict(maxiter=300, xatol=1e-3, fatol=1e-2,
                                initial_simplex=simplex))
    theta = res.x
    z, ll, H = M.mode(theta, M.zprev)
    n = M.n
    # posterior covariance (dense) for F_c = mu + S_c over interior cells
    Hd = H.toarray()
    Cov = np.linalg.inv(Hd)
    idx = M.interior
    mean_F = z[n] + z[idx]
    var_F = Cov[idx, idx] + Cov[n, n] + 2 * Cov[idx, n]
    sd_F = np.sqrt(np.maximum(var_F, 1e-12))
    site_mean = float(mean_F.mean())
    exceed = float(np.clip(np.mean(ndtr((mean_F - t_act) / sd_F)), 0, 1))
    out = {"site_mean": site_mean, "exceed_frac": exceed}
    with open(args.output, "w") as fh:
        json.dump(out, fh)
    info = dict(sigma=float(np.exp(theta[0])), phi=float(np.exp(theta[1])),
                tau=float(np.exp(theta[2])), beta=float(theta[3]),
                mu=float(z[n]), alpha=float(z[n + 1]), gamma=float(z[n + 2]),
                naive_mean=float(df["log_conc"].mean()), nfev=int(res.nfev),
                secs=round(time.time() - t0, 1))
    import sys
    print(json.dumps(out), json.dumps(info), file=sys.stderr)


if __name__ == "__main__":
    main()

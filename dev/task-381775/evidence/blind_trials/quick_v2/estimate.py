"""Preferential-sampling geostatistics estimator.

Joint model on a regular grid: latent Matern(nu=1) field S on cell centres,
Poisson counts of sample locations per cell with log-intensity
alpha + beta*S + gamma*d, Gaussian measurements Y = mu + S + eps.
Hyperparameters are fitted by maximising the Laplace-approximated marginal
likelihood; the targets are computed from the Laplace posterior of S.
"""
import argparse
import json
import os
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import kv
from scipy.stats import norm

L_SITE = 10.0


def seg_dist(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    den = dx * dx + dy * dy
    if den == 0:
        t = np.zeros_like(px)
    else:
        t = np.clip(((px - x1) * dx + (py - y1) * dy) / den, 0, 1)
    return np.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def road_distance(px, py, roads):
    d = np.full(px.shape, np.inf)
    for _, r in roads.groupby("road_id"):
        r = r.sort_values("vertex")
        xs, ys = r["x_km"].to_numpy(), r["y_km"].to_numpy()
        for k in range(len(xs) - 1):
            d = np.minimum(d, seg_dist(px, py, xs[k], ys[k], xs[k + 1], ys[k + 1]))
    return d


def matern1(h, phi):
    u = h / phi
    out = np.ones_like(u)
    m = u > 0
    out[m] = u[m] * kv(1, u[m])
    return out


class Model:
    def __init__(self, samples, roads, n_grid):
        self.n = n_grid
        h = L_SITE / n_grid
        self.A = h * h
        c = (np.arange(n_grid) + 0.5) * h
        gx, gy = np.meshgrid(c, c, indexing="ij")
        self.gx, self.gy = gx.ravel(), gy.ravel()
        self.m = self.gx.size
        ii, jj = np.meshgrid(np.arange(n_grid), np.arange(n_grid), indexing="ij")
        ii, jj = ii.ravel(), jj.ravel()
        di = np.abs(ii[:, None] - ii[None, :])
        dj = np.abs(jj[:, None] - jj[None, :])
        self.lag_idx = di * n_grid + dj
        li, lj = np.meshgrid(np.arange(n_grid), np.arange(n_grid), indexing="ij")
        self.lag_h = h * np.hypot(li, lj).ravel()
        self.eye = np.eye(self.m)
        self.d = road_distance(self.gx, self.gy, roads)
        x = samples["x_km"].to_numpy()
        y = samples["y_km"].to_numpy()
        ix = np.clip((x / h).astype(int), 0, n_grid - 1)
        iy = np.clip((y / h).astype(int), 0, n_grid - 1)
        self.cell = ix * n_grid + iy
        self.Y = samples["log_conc"].to_numpy()
        self.N = np.bincount(self.cell, minlength=self.m).astype(float)
        self.Ysum = np.bincount(self.cell, weights=self.Y, minlength=self.m)
        self.Y2sum = np.bincount(self.cell, weights=self.Y ** 2, minlength=self.m)
        self.nobs = len(self.Y)
        self.f = np.zeros(self.m)
        self._phi_cache = None

    def corr(self, phi):
        if self._phi_cache is None or self._phi_cache[0] != phi:
            self._phi_cache = (phi, matern1(self.lag_h, phi)[self.lag_idx])
        return self._phi_cache[1]

    def unpack(self, th):
        mu, ls, lphi, ltau, a, b, g = th
        return mu, np.exp(ls), np.exp(lphi), np.exp(ltau), a, b, g

    def loglik(self, f, mu, tau, a, b, g):
        eta = a + b * f + g * self.d
        lam = self.A * np.exp(eta)
        # Gaussian part: sum over obs in cell of (Y - mu - f)^2
        r = mu + f
        ss = self.Y2sum - 2 * r * self.Ysum + self.N * r * r
        ll = np.sum(self.N * eta - lam) - 0.5 * np.sum(ss) / tau ** 2 \
            - self.nobs * np.log(tau)
        grad = self.N * b - b * lam + (self.Ysum - self.N * r) / tau ** 2
        W = b * b * lam + self.N / tau ** 2
        return ll, grad, W

    def laplace(self, th, need_post=False, maxit=50):
        mu, sig, phi, tau, a, b, g = self.unpack(th)
        K = sig ** 2 * self.corr(phi) + 1e-8 * sig ** 2 * self.eye
        f = self.f.copy()
        # check warm start sanity
        Kinv_f = None
        psi_old = -np.inf
        for it in range(maxit):
            ll, grad, W = self.loglik(f, mu, tau, a, b, g)
            sW = np.sqrt(W)
            B = self.eye + sW[:, None] * K * sW[None, :]
            Lc = np.linalg.cholesky(B)
            bvec = W * f + grad
            t = solve_triangular(Lc, sW * (K @ bvec), lower=True)
            t = solve_triangular(Lc.T, t, lower=False)
            a_new = bvec - sW * t
            f_new = K @ a_new
            # step halving on psi
            step = 1.0
            a_old = Kinv_f
            while True:
                ll_n, _, _ = self.loglik(f_new, mu, tau, a, b, g)
                psi = -0.5 * a_new @ f_new + ll_n
                if psi >= psi_old - 1e-10 or step < 1e-3 or a_old is None:
                    break
                step *= 0.5
                a_new = a_old + step * (a_new - a_old)
                f_new = K @ a_new
            conv = abs(psi - psi_old) < 1e-9 * max(1.0, abs(psi))
            f, Kinv_f, psi_old = f_new, a_new, psi
            if conv:
                break
        self.nit = it
        ll, grad, W = self.loglik(f, mu, tau, a, b, g)
        sW = np.sqrt(W)
        B = self.eye + sW[:, None] * K * sW[None, :]
        Lc = np.linalg.cholesky(B)
        logml = -0.5 * Kinv_f @ f + ll - np.sum(np.log(np.diag(Lc)))
        self.f = f
        if not need_post:
            return logml
        v = solve_triangular(Lc, sW[:, None] * K, lower=True)
        var = np.diag(K) - np.sum(v * v, axis=0)
        return logml, f, np.maximum(var, 1e-12)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--grid", type=int, default=30)
    p.add_argument("--budget", type=float, default=420.0)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    t0 = time.time()
    samples = pd.read_csv(os.path.join(args.data_dir, "samples.csv"))
    roads = pd.read_csv(os.path.join(args.data_dir, "roads.csv"))
    with open(os.path.join(args.data_dir, "site.json")) as fh:
        t_level = float(json.load(fh)["log_action_level"])

    mdl = Model(samples, roads, args.grid)
    Y = mdl.Y
    n = mdl.nobs
    th0 = np.array([Y.mean(), np.log(Y.std() * 0.9), np.log(1.0),
                    np.log(Y.std() * 0.3), np.log(n / 100.0), 0.0, 0.0])

    budget = args.budget
    best = {"v": np.inf, "th": th0.copy(), "n": 0}

    class Timeout(Exception):
        pass

    def obj(th):
        if time.time() - t0 > budget:
            raise Timeout
        if np.any(~np.isfinite(th)) or th[2] < np.log(0.05) or th[2] > np.log(20)                 or th[3] < np.log(1e-3) or th[1] > np.log(50):
            return 1e10
        try:
            v = -mdl.laplace(th)
        except np.linalg.LinAlgError:
            return 1e10
        if not np.isfinite(v):
            return 1e10
        best["n"] += 1
        if v < best["v"]:
            best["v"], best["th"] = v, th.copy()
            if args.verbose:
                print(best["n"], round(time.time() - t0, 1), v, np.round(th, 4), flush=True)
        return v

    lo = np.array([-np.inf, np.log(0.02), np.log(0.08), np.log(1e-3), -np.inf, -5.0, -20.0])
    hi = np.array([np.inf, np.log(20.0), np.log(15.0), np.log(10.0), np.inf, 5.0, 20.0])

    def fg(th):
        th = np.clip(th, lo, hi)
        f_base = mdl.f.copy()
        v0 = obj(th)
        f_mode = mdl.f.copy()
        g = np.zeros_like(th)
        eps = 1e-4
        for k in range(len(th)):
            e = th.copy()
            e[k] += eps
            mdl.f = f_mode.copy()
            g[k] = (obj(e) - v0) / eps
        mdl.f = f_mode
        return v0, g

    try:
        minimize(fg, th0, jac=True, method="L-BFGS-B",
                 bounds=list(zip(lo, hi)),
                 options={"maxiter": 200, "ftol": 1e-10, "gtol": 1e-4})
    except Timeout:
        pass
    th = best["th"]
    _, f, var = mdl.laplace(th, need_post=True)
    mu = th[0]
    site_mean = float(mu + f.mean())
    exceed = float(np.mean(norm.sf((t_level - mu - f) / np.sqrt(var))))
    exceed = min(max(exceed, 0.0), 1.0)
    with open(args.output, "w") as fh:
        json.dump({"site_mean": site_mean, "exceed_frac": exceed}, fh)
    mu, sig, phi, tau, a, b, g = mdl.unpack(th)
    print(json.dumps({"mu": mu, "sigma": sig, "phi": phi, "tau": tau, "alpha": a,
                      "beta": b, "gamma": g, "site_mean": site_mean,
                      "exceed_frac": exceed, "naive_mean": float(Y.mean()),
                      "naive_exceed": float(np.mean(Y > t_level)),
                      "nfev": best["n"],
                      "time": time.time() - t0}))


if __name__ == "__main__":
    main()

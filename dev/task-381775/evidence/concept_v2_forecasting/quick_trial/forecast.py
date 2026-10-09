"""Forecaster for weekly unit counts.

Model (fitted by maximum likelihood):
  log mu[u,t] = log exposure[u,t] + a[u] + season(t) + x[t] + delta * s[u,t]
  season(t)  : annual Fourier series (3 harmonics), shared by all units
  x[t]       : shared latent AR(1) factor, x[t] = phi x[t-1] + sigma eps[t]
  s[u,t]     : per-unit two-state Markov "outbreak" indicator (p01, p11)
  y[u,t] | . ~ NegBin(mean mu, size k0 in state 0, k1 in state 1)

Filtering: x on a grid (exact), outbreak states by assumed-density filtering
(joint posterior approximated as p(x) * prod_u p(s_u)). The same filter gives the
likelihood used for fitting (L-BFGS with parallel finite-difference gradients).
"""
import math
import time

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.optimize import minimize
from scipy.special import gammaln

PERIOD = 365.25 / 7.0
NH = 3          # Fourier harmonics
G = 33          # grid size for latent factor
YMAX = 600
TIME_BUDGET = 150.0  # seconds for the optimiser
NEXTRA = 7      # logk0, atanh phi, log sigma, log delta, log k1, logit p01, logit p11
TRACE = False   # print optimiser progress


def fourier(weeks):
    w = np.asarray(weeks, dtype=float)
    cols = []
    for h in range(1, NH + 1):
        cols.append(np.sin(2 * np.pi * h * w / PERIOD))
        cols.append(np.cos(2 * np.pi * h * w / PERIOD))
    return np.stack(cols, axis=-1)


@njit(cache=False)
def _sig(z):
    return 1.0 / (1.0 + math.exp(-z))


@njit(cache=False)
def unpack(th, U, nb):
    a = th[:U]
    b = th[U:U + nb]
    o = U + nb
    k0 = math.exp(th[o])
    phi = math.tanh(th[o + 1])
    sigma = math.exp(th[o + 2])
    delta = math.exp(th[o + 3])
    k1 = math.exp(th[o + 4])
    p01 = _sig(th[o + 5])
    p11 = _sig(th[o + 6])
    return a, b, k0, phi, sigma, delta, k1, p01, p11


@njit(cache=False)
def make_grid(phi, sigma, Gn):
    sd = sigma / math.sqrt(max(1.0 - phi * phi, 1e-6))
    grid = np.linspace(-5.0 * sd, 5.0 * sd, Gn)
    T = np.empty((Gn, Gn))
    for i in range(Gn):
        s = 0.0
        for j in range(Gn):
            d = (grid[j] - phi * grid[i]) / sigma
            T[i, j] = math.exp(-0.5 * d * d)
            s += T[i, j]
        for j in range(Gn):
            T[i, j] /= s
    p0 = np.empty(Gn)
    s = 0.0
    for g in range(Gn):
        p0[g] = math.exp(-0.5 * (grid[g] / sd) ** 2)
        s += p0[g]
    p0 /= s
    return grid, T, p0


@njit(cache=False)
def lgam(x):
    return math.lgamma(x)


@njit(cache=False)
def nb_logpmf(y, lm, k):
    l1 = math.log(k + math.exp(lm))
    return lgam(y + k) - lgam(k) - lgam(y + 1.0) + k * (math.log(k) - l1) + y * (lm - l1)


@njit(cache=False)
def step_update(yrow, lbrow, grid, q, pi_pred, k0, k1, delta):
    """One filtering update. Returns log p(y_t), posterior x weights, posterior pi."""
    U = yrow.shape[0]
    Gn = grid.shape[0]
    L0 = np.empty((U, Gn))
    L1 = np.empty((U, Gn))
    ll = np.zeros(Gn)
    for u in range(U):
        y = yrow[u]
        c0 = lgam(y + k0) - lgam(k0) - lgam(y + 1.0)
        c1 = lgam(y + k1) - lgam(k1) - lgam(y + 1.0)
        lk0 = math.log(k0)
        lk1 = math.log(k1)
        pu = pi_pred[u]
        for g in range(Gn):
            lm = lbrow[u] + grid[g]
            e = math.exp(lm)
            l0 = c0 + k0 * (lk0 - math.log(k0 + e)) + y * (lm - math.log(k0 + e))
            lm1 = lm + delta
            e1 = math.exp(lm1)
            l1 = c1 + k1 * (lk1 - math.log(k1 + e1)) + y * (lm1 - math.log(k1 + e1))
            m = max(l0, l1)
            a0 = (1.0 - pu) * math.exp(l0 - m)
            a1 = pu * math.exp(l1 - m)
            L0[u, g] = a0
            L1[u, g] = a1
            ll[g] += m + math.log(a0 + a1)
    m = ll.max()
    w = np.empty(Gn)
    tot = 0.0
    for g in range(Gn):
        w[g] = q[g] * math.exp(ll[g] - m)
        tot += w[g]
    for g in range(Gn):
        w[g] /= tot
    pi_post = np.empty(U)
    for u in range(U):
        s = 0.0
        for g in range(Gn):
            s += w[g] * L1[u, g] / (L0[u, g] + L1[u, g])
        pi_post[u] = min(max(s, 1e-12), 1.0 - 1e-12)
    return m + math.log(tot), w, pi_post


@njit(cache=False)
def run_filter(th, Y, logE, F, Gn):
    U, N = Y.shape
    nb = F.shape[1]
    a, b, k0, phi, sigma, delta, k1, p01, p11 = unpack(th, U, nb)
    grid, T, p0 = make_grid(phi, sigma, Gn)
    seas = F @ b
    pi = np.full(U, p01 / (p01 + 1.0 - p11))
    p = p0.copy()
    total = 0.0
    lb = np.empty(U)
    for t in range(N):
        if t > 0:
            q = np.zeros(Gn)
            for i in range(Gn):
                for j in range(Gn):
                    q[j] += p[i] * T[i, j]
            pi_pred = pi * p11 + (1.0 - pi) * p01
        else:
            q = p
            pi_pred = pi
        for u in range(U):
            lb[u] = logE[u, t] + a[u] + seas[t]
        lt, p, pi = step_update(Y[:, t], lb, grid, q, pi_pred, k0, k1, delta)
        total += lt
    return total, p, pi


@njit(parallel=True, cache=False)
def batch_ll(TH, Y, logE, F, Gn):
    n = TH.shape[0]
    out = np.empty(n)
    for i in prange(n):
        out[i] = run_filter(TH[i], Y, logE, F, Gn)[0]
    return out


class Forecaster:
    def __init__(self, history_csv):
        d = pd.read_csv(history_csv)
        Y = d.pivot(index="unit", columns="week", values="count").sort_index()
        E = d.pivot(index="unit", columns="week", values="exposure").sort_index()
        self.weeks = Y.columns.values.astype(int)
        self.Y = np.ascontiguousarray(Y.values.astype(np.float64))
        self.logE = np.ascontiguousarray(np.log(E.values.astype(np.float64)))
        self.U, self.N = self.Y.shape
        self.F = np.ascontiguousarray(fourier(self.weeks))
        self.nb = self.F.shape[1]
        self._fit()
        (self.a, self.b, self.k0, self.phi, self.sigma, self.delta, self.k1,
         self.p01, self.p11) = unpack(self.theta, self.U, self.nb)
        self.grid, self.T, _ = make_grid(self.phi, self.sigma, G)
        _, self.p, self.pi = run_filter(self.theta, self.Y, self.logE, self.F, G)
        self.y_range = np.arange(YMAX + 1, dtype=np.float64)
        self.lgy = gammaln(self.y_range + 1)

    def _fit(self):
        U = self.U
        r = self.Y / np.exp(self.logE)
        a0 = np.log(r.mean(1) + 1e-3)
        rel = np.log((r / r.mean(1, keepdims=True)).mean(0) + 1e-3)
        b0, *_ = np.linalg.lstsq(np.c_[np.ones(self.N), self.F], rel, rcond=None)
        a0 = a0 + b0[0] - 0.02
        th0 = np.r_[a0, b0[1:], math.log(25.0), math.atanh(0.5), math.log(0.035),
                    math.log(0.6), math.log(8.0), -4.0, 1.5]
        n = len(th0)
        h = 1e-6
        args = (self.Y, self.logE, self.F, G)
        best = [np.inf, th0.copy()]
        t_start = time.time()

        def fg(th):
            TH = np.empty((n + 1, n))
            TH[:] = th
            for i in range(n):
                TH[i, i] += h
            v = -batch_ll(TH, *args)
            v[~np.isfinite(v)] = 1e12
            f0 = v[-1]
            if f0 < best[0]:
                best[0], best[1] = f0, th.copy()
            return f0, (v[:n] - f0) / h

        def cb(xk):
            if TRACE:
                print(round(time.time() - t_start, 1), best[0])
            if time.time() - t_start > TIME_BUDGET:
                raise StopIteration

        try:
            res = minimize(fg, th0, jac=True, method="L-BFGS-B", callback=cb,
                           options={"maxiter": 400})
            self.fit_msg = (res.nit, str(res.message))
        except StopIteration:
            self.fit_msg = ("time budget reached",)
        self.theta = best[1]
        self.fit_ll = -best[0]

    def predict(self, week, exposure):
        exposure = np.asarray(exposure, dtype=float)
        q = self.p @ self.T
        pi_pred = self.pi * self.p11 + (1.0 - self.pi) * self.p01
        self._q, self._pi_pred = q, pi_pred
        s = float(fourier([week])[0] @ self.b)
        y = self.y_range
        keep = q > 1e-12
        qg = q[keep]
        gg = self.grid[keep]
        out = np.zeros((self.U, YMAX + 1))
        comps = []
        for k, dl in ((self.k0, 0.0), (self.k1, self.delta)):
            comps.append((k, dl, gammaln(y + k) - gammaln(k) - self.lgy))
        for u in range(self.U):
            for si, (k, dl, lc) in enumerate(comps):
                wgt = pi_pred[u] if si == 1 else 1.0 - pi_pred[u]
                mu = exposure[u] * np.exp(self.a[u] + s + gg + dl)
                l1 = np.log(k + mu)
                lp = (lc[None, :] + (k * (math.log(k) - l1))[:, None]
                      + y[None, :] * (np.log(mu) - l1)[:, None])
                out[u] += wgt * (qg @ np.exp(lp))
        out = np.maximum(out, 1e-300)
        out /= out.sum(1, keepdims=True)
        self._lb = np.log(exposure) + self.a + s
        return out

    def update(self, week, counts):
        counts = np.asarray(counts, dtype=np.float64)
        _, self.p, self.pi = step_update(counts, self._lb, self.grid, self._q,
                                         self._pi_pred, self.k0, self.k1, self.delta)

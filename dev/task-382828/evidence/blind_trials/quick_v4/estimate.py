#!/usr/bin/env python3
"""Tully-Fisher calibration by full maximum likelihood for a magnitude- and
velocity-limited catalogue.

Model of the catalogue density of (cz, mag, logw), given the stated errors:
    integral over eta, r of
      phi(eta) N(logw-eta; sw) r^2 N(cz-r; sigma_v) g(mag - mu(r) | eta, sm)
divided by the selection probability (mag <= mag_limit, cz in range).
phi  : line-width function, exp(natural cubic spline).
g    : scatter density convolved with the magnitude error; scatter is a
       zero-mean two-component normal mixture whose parameters vary with eta.
"""
import os
import sys

os.environ.setdefault("NUMBA_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
if "NUMBA_CACHE_DIR" not in os.environ:
    os.environ["NUMBA_CACHE_DIR"] = os.path.join(os.getcwd(), ".numba_cache")

import argparse
import json
import math
import time

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize, brentq
from scipy.stats import norm

NK = 10   # Gauss-Hermite nodes in eta
NR = 7    # Gauss-Hermite nodes in r
NSC = 8   # scatter parameters
ISQ2PI = 1.0 / math.sqrt(2.0 * math.pi)


@njit(cache=False)
def _sc(x, sc):
    q = sc[0] + sc[1] * x
    if q > 30.0:
        q = 30.0
    if q < -30.0:
        q = -30.0
    p = 1.0 / (1.0 + math.exp(-q))
    d = sc[2] + sc[3] * x
    l1 = sc[4] + sc[5] * x
    l2 = sc[6] + sc[7] * x
    f1 = 1.0
    f2 = 1.0
    if l1 > 1.0:
        l1 = 1.0
        f1 = 0.0
    if l1 < -5.0:
        l1 = -5.0
        f1 = 0.0
    if l2 > 1.0:
        l2 = 1.0
        f2 = 0.0
    if l2 < -5.0:
        l2 = -5.0
        f2 = 0.0
    return p, d, math.exp(l1), math.exp(l2), f1, f2


@njit(cache=False)
def _chain(g, x, p, f1, f2, dm0, dp, dd, dl1, dl2, scale):
    pp = p * (1.0 - p)
    g[0] += scale * dm0
    g[1] += scale * dm0 * x
    g[2] += scale * dp * pp
    g[3] += scale * dp * pp * x
    g[4] += scale * dd
    g[5] += scale * dd * x
    g[6] += scale * dl1 * f1
    g[7] += scale * dl1 * f1 * x
    g[8] += scale * dl2 * f2
    g[9] += scale * dl2 * f2 * x


@njit(parallel=True, cache=False)
def _numer(a, b, sc, eta, logphi, mres, rw, sm):
    """returns per-galaxy log numerator, d/d(a,b,sc) (n,10), node weights (n,nk)"""
    n, nk = eta.shape
    nr = mres.shape[1]
    ll = np.zeros(n)
    G = np.zeros((n, 10))
    W = np.zeros((n, nk))
    for i in prange(n):
        s = 0.0
        sm2 = sm[i] * sm[i]
        gi = np.zeros(10)
        for k in range(nk):
            x = eta[i, k] - 2.5
            p, d, s1, s2, f1, f2 = _sc(x, sc)
            m0 = a + b * x
            mu1 = m0 + (1.0 - p) * d
            mu2 = m0 - p * d
            iv1 = 1.0 / (s1 * s1 + sm2)
            iv2 = 1.0 / (s2 * s2 + sm2)
            c1 = math.sqrt(iv1)
            c2 = math.sqrt(iv2)
            S1 = 0.0
            S2 = 0.0
            A1 = 0.0
            A2 = 0.0
            Q1 = 0.0
            Q2 = 0.0
            for j in range(nr):
                y = mres[i, j]
                y1 = y - mu1
                y2 = y - mu2
                t1 = rw[i, j] * c1 * math.exp(-0.5 * y1 * y1 * iv1)
                t2 = rw[i, j] * c2 * math.exp(-0.5 * y2 * y2 * iv2)
                S1 += t1
                S2 += t2
                A1 += t1 * y1
                A2 += t2 * y2
                Q1 += t1 * y1 * y1
                Q2 += t2 * y2 * y2
            A1 *= iv1 * p
            A2 *= iv2 * (1.0 - p)
            Q1 = (Q1 * iv1 * iv1 - S1 * iv1) * s1 * s1 * p
            Q2 = (Q2 * iv2 * iv2 - S2 * iv2) * s2 * s2 * (1.0 - p)
            ph = math.exp(logphi[i, k])
            acc = ph * (p * S1 + (1.0 - p) * S2)
            W[i, k] = acc
            s += acc
            _chain(gi, x, p, f1, f2, A1 + A2, S1 - S2 - d * (A1 + A2),
                   (1.0 - p) * A1 - p * A2, Q1, Q2, ph)
        s += 1e-300
        ll[i] = math.log(s)
        for t in range(10):
            G[i, t] = gi[t] / s
        for k in range(nk):
            W[i, k] /= s
    return ll, G, W


@njit(cache=False)
def _logz(a, b, sc, egrid, lphig, dlim, rwz, smn):
    ns = smn.shape[0]
    ne = egrid.shape[0]
    nr = dlim.shape[0]
    Z = np.zeros(ns)
    G = np.zeros((ns, 10))
    W = np.zeros((ns, ne))
    for k in range(ne):
        x = egrid[k] - 2.5
        p, d, s1, s2, f1, f2 = _sc(x, sc)
        m0 = a + b * x
        mu1 = m0 + (1.0 - p) * d
        mu2 = m0 - p * d
        ph = math.exp(lphig[k])
        for q in range(ns):
            sm2 = smn[q] * smn[q]
            v1 = s1 * s1 + sm2
            v2 = s2 * s2 + sm2
            i1 = 1.0 / math.sqrt(v1)
            i2 = 1.0 / math.sqrt(v2)
            C1 = 0.0
            C2 = 0.0
            D1 = 0.0
            D2 = 0.0
            E1 = 0.0
            E2 = 0.0
            for j in range(nr):
                z1 = (dlim[j] - mu1) * i1
                z2 = (dlim[j] - mu2) * i2
                C1 += rwz[j] * 0.5 * math.erfc(-z1 * 0.7071067811865476)
                C2 += rwz[j] * 0.5 * math.erfc(-z2 * 0.7071067811865476)
                e1 = rwz[j] * 0.3989422804014327 * math.exp(-0.5 * z1 * z1)
                e2 = rwz[j] * 0.3989422804014327 * math.exp(-0.5 * z2 * z2)
                D1 += e1
                D2 += e2
                E1 += e1 * z1
                E2 += e2 * z2
            D1 *= p * i1
            D2 *= (1.0 - p) * i2
            E1 *= p * s1 * s1 / v1
            E2 *= (1.0 - p) * s2 * s2 / v2
            acc = ph * (p * C1 + (1.0 - p) * C2)
            Z[q] += acc
            W[q, k] = acc
            _chain(G[q], x, p, f1, f2, -(D1 + D2), C1 - C2 + d * (D1 + D2),
                   -(1.0 - p) * D1 + p * D2, -E1, -E2, ph)
    return Z, G, W


def spline_basis(knots, x):
    """Natural cubic spline basis (values at knots -> value at x), linear
    extrapolation outside the knot range."""
    J = len(knots)
    cs = CubicSpline(knots, np.eye(J), bc_type="natural", axis=0)
    xc = np.clip(x, knots[0], knots[-1])
    B = cs(xc)
    lo = x < knots[0]
    hi = x > knots[-1]
    if lo.any():
        B[lo] += np.outer(x[lo] - knots[0], cs(knots[0], 1))
    if hi.any():
        B[hi] += np.outer(x[hi] - knots[-1], cs(knots[-1], 1))
    return B


class Model:
    def __init__(self, df, info, nknots=9):
        self.cz = df["cz"].to_numpy(float)
        self.m = df["mag"].to_numpy(float)
        self.sm = df["mag_err"].to_numpy(float)
        self.w = df["logw"].to_numpy(float)
        self.sw = df["logw_err"].to_numpy(float)
        self.mlim = float(info["mag_limit"])
        self.czmin = float(info["cz_min"])
        self.czmax = float(info["cz_max"])
        self.sv = float(info["sigma_v"])
        n = len(self.cz)
        self.n = n
        xk, wk = np.polynomial.hermite.hermgauss(NK)
        xr, wr = np.polynomial.hermite.hermgauss(NR)
        wk = wk / math.sqrt(math.pi)
        wr = wr / math.sqrt(math.pi)
        self.eta = self.w[:, None] + math.sqrt(2.0) * self.sw[:, None] * xk[None, :]
        r = self.cz[:, None] + math.sqrt(2.0) * self.sv * xr[None, :]
        ok = r > 1.0
        rs = np.where(ok, r, 1.0)
        self.mres = self.m[:, None] - (5.0 * np.log10(rs) + 15.0)
        self.rw = np.where(ok, wr[None, :] * (rs / 1e4) ** 2, 0.0)
        self.logwk = np.log(wk)[None, :]
        # line-width function knots
        lo, hi = np.percentile(self.w, [0.2, 99.8])
        self.knots = np.linspace(lo - 0.03, hi + 0.03, nknots)
        self.J = nknots
        self.Beta = spline_basis(self.knots, self.eta.ravel())
        # normalisation grids
        self.egrid = np.arange(self.knots[0] - 0.45, self.knots[-1] + 0.3, 0.015)
        self.Bg = spline_basis(self.knots, self.egrid)
        rlo = max(self.czmin - 6.0 * self.sv, 1.0)
        rhi = self.czmax + 6.0 * self.sv
        rg = np.linspace(rlo, rhi, 240)
        dr = rg[1] - rg[0]
        win = norm.cdf((self.czmax - rg) / self.sv) - norm.cdf((self.czmin - rg) / self.sv)
        tw = np.full(rg.size, dr)
        tw[0] = tw[-1] = 0.5 * dr
        # extra factor: 1/(sqrt(2pi)) constants are irrelevant
        self.rwz = tw * win * (rg / 1e4) ** 2
        self.dlim = self.mlim - (5.0 * np.log10(rg) + 15.0)
        s2 = self.sm ** 2
        if s2.max() - s2.min() < 1e-10:
            self.smn = np.array([math.sqrt(s2.mean())])
            self.Lag = np.ones((n, 1))
        else:
            nodes = np.linspace(s2.min(), s2.max(), 4)
            self.smn = np.sqrt(nodes)
            L = np.ones((n, 4))
            for q in range(4):
                for t in range(4):
                    if t != q:
                        L[:, q] *= (s2 - nodes[t]) / (nodes[q] - nodes[t])
            self.Lag = L
        self.Lsum = self.Lag.sum(0)
        self.nev = 0

    def fun_grad(self, th):
        a, b = th[0], th[1]
        sc = np.ascontiguousarray(th[2:2 + NSC])
        c = th[2 + NSC:]
        logphi = (self.Beta @ c).reshape(self.n, NK) + self.logwk
        ll, G, W = _numer(a, b, sc, self.eta, logphi, self.mres, self.rw, self.sm)
        Z, GZ, WZ = _logz(a, b, sc, self.egrid, self.Bg @ c, self.dlim, self.rwz, self.smn)
        Z = Z + 1e-300
        self.nev += 1
        cm = c[self.J // 2]
        val = -(ll.sum() - float(self.Lsum @ np.log(Z))) + 0.5 * 1e-2 * cm ** 2 * self.n
        g = np.empty_like(th)
        lz = self.Lsum / Z
        g[:10] = -(G.sum(0) - lz @ GZ)
        g[10:] = -(self.Beta.T @ W.ravel() - self.Bg.T @ (lz @ WZ))
        g[10 + self.J // 2] += 1e-2 * cm * self.n
        return val / self.n, g / self.n

    def nll(self, th):
        return self.fun_grad(th)[0]

    def bounds(self):
        bd = [(-30, -10), (-20, 0),
              (-4, 4), (-12, 12), (-2.5, 2.5), (-6, 6),
              (math.log(0.03), math.log(2.0)), (-5, 5),
              (math.log(0.03), math.log(2.0)), (-5, 5)]
        bd += [(-40, 40)] * self.J
        return bd


def mix_params(sc, eta):
    x = eta - 2.5
    p = 1.0 / (1.0 + math.exp(-(sc[0] + sc[1] * x)))
    d = sc[2] + sc[3] * x
    s1 = math.exp(min(max(sc[4] + sc[5] * x, -5.0), 1.0))
    s2 = math.exp(min(max(sc[6] + sc[7] * x, -5.0), 1.0))
    return p, (1 - p) * d, -p * d, s1, s2


def mix_quantile(sc, eta, q):
    p, m1, m2, s1, s2 = mix_params(sc, eta)
    f = lambda e: p * norm.cdf((e - m1) / s1) + (1 - p) * norm.cdf((e - m2) / s2) - q
    lo = min(m1 - 10 * s1, m2 - 10 * s2)
    hi = max(m1 + 10 * s1, m2 + 10 * s2)
    return float(brentq(f, lo, hi, xtol=1e-7))


def initial_ab(mod):
    # crude start: regress M_est = mag - mu(cz) on logw for the nearer half
    M = mod.m - (5 * np.log10(mod.cz) + 15)
    A = np.vstack([np.ones(mod.n), mod.w - 2.5]).T
    co = np.linalg.lstsq(A, M, rcond=None)[0]
    return float(co[0]), float(min(co[1] * 1.3, -2.0))


def fit(df, info, tmax=330.0, verbose=False):
    t0 = time.time()
    mod = Model(df, info)
    a0, b0 = initial_ab(mod)
    # initial phi: log of histogram density of logw at the knots
    h, ed = np.histogram(mod.w, bins=40)
    hc = 0.5 * (ed[1:] + ed[:-1])
    c0 = np.log(np.interp(mod.knots, hc, h + 1.0))
    c0 = c0 - c0[mod.J // 2]
    bd = mod.bounds()
    starts = [
        np.array([0.0, 0.0, 0.0, 0.0, math.log(0.35), 0.0, math.log(0.45), 0.0]),
        np.array([-1.0, 0.0, 0.5, 0.0, math.log(0.5), 0.0, math.log(0.3), 0.0]),
        np.array([-1.0, 0.0, -0.5, 0.0, math.log(0.5), 0.0, math.log(0.3), 0.0]),
    ]
    hard = t0 + 430.0
    state = {"f": np.inf, "x": None}

    class _Stop(Exception):
        pass

    def fg(th):
        if time.time() > hard and state["x"] is not None:
            raise _Stop()
        f, g = mod.fun_grad(th)
        if np.isfinite(f) and f < state["f"]:
            state["f"] = f
            state["x"] = th.copy()
        return f, g

    def run(th):
        try:
            r = minimize(fg, th, jac=True, method="L-BFGS-B", bounds=bd,
                         options=dict(maxiter=400, maxfun=600, ftol=1e-11, gtol=1e-7))
            return r.fun, r.x
        except _Stop:
            return state["f"], state["x"]

    th = np.concatenate([[a0, b0], starts[0], c0])
    bf, bx = run(th)
    if verbose:
        print("stage1", bf, time.time() - t0, bx[:10].round(3))
    base = bx.copy()
    t_one = time.time() - t0
    for s in starts[1:]:
        if time.time() - t0 + 1.2 * t_one > tmax:
            break
        th = base.copy()
        th[2:2 + NSC] = s
        f, x = run(th)
        if verbose:
            print("start", f, time.time() - t0, x[:10].round(3))
        if f < bf:
            bf, bx = f, x

    class _R:
        pass
    best = _R()
    best.fun = bf
    best.x = bx
    th = best.x
    sc = th[2:2 + NSC]
    out = {
        "zero_point": float(th[0]),
        "slope": float(th[1]),
        "scatter_quantiles": [
            [mix_quantile(sc, 2.3, 0.1), mix_quantile(sc, 2.3, 0.9)],
            [mix_quantile(sc, 2.7, 0.1), mix_quantile(sc, 2.7, 0.9)],
        ],
    }
    return out, best, mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    df = pd.read_csv(os.path.join(args.data_dir, "galaxies.csv"))
    with open(os.path.join(args.data_dir, "survey.json")) as f:
        info = json.load(f)
    out, best, mod = fit(df, info, verbose=args.verbose)
    with open(args.output, "w") as f:
        json.dump(out, f)
    if args.verbose:
        print(out, mod.nev)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Tully-Fisher calibration by full maximum likelihood with selection.

Model per galaxy (eta, M, r):  density  phi(eta) * p(M | eta) * r^2
  cz  = r + N(0, sigma_v)
  mag = M + 5 log10 r + 15 + N(0, mag_err)
  logw = eta + N(0, logw_err)
  selected iff mag <= mag_limit and cz_min <= cz <= cz_max
p(M | eta): two-component Gaussian mixture around a + b (eta - 2.5), mean zero, with
all shape parameters piecewise-linear functions of eta.  phi(eta): exp of a piecewise
linear function on knots.  Likelihood = p(mag, cz, logw | selected, errors).
"""
import os
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import argparse
import json
import math
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize, brentq
from scipy.special import ndtr
import numba as nb

NCH = 2          # parallel chunks
NR = 7           # r nodes per galaxy
DETA = 0.01      # eta node spacing
SQ2PI = math.sqrt(2.0 * math.pi)


@nb.njit(parallel=True, fastmath=True)
def gal_ll(D, wr, w, sw, sm2, eta0, deta, c, v, W, bounds):
    """sum_i log L_i and gradients wrt node quantities c, v, W (shape (n_eta, 2))."""
    ne = c.shape[0]
    nr = D.shape[1]
    nch = bounds.shape[0] - 1
    K = c.shape[1]
    Gc = np.zeros((nch, ne, K))
    Gv = np.zeros((nch, ne, K))
    GW = np.zeros((nch, ne, K))
    tot = np.zeros(nch)
    for ch in nb.prange(nch):
        A0 = np.zeros((ne, K))
        A1 = np.zeros((ne, K))
        A2 = np.zeros((ne, K))
        ee = np.zeros(ne)
        for i in range(bounds[ch], bounds[ch + 1]):
            lo = int(math.ceil((w[i] - 4.0 * sw[i] - eta0) / deta))
            hi = int(math.floor((w[i] + 4.0 * sw[i] - eta0) / deta))
            if lo < 0:
                lo = 0
            if hi > ne - 1:
                hi = ne - 1
            L = 0.0
            for n in range(lo, hi + 1):
                x = (w[i] - (eta0 + n * deta)) / sw[i]
                e = math.exp(-0.5 * x * x)
                ee[n] = e
                for k in range(K):
                    V = v[n, k] + sm2[i]
                    iV = 1.0 / V
                    pre = math.sqrt(iV)
                    a0 = 0.0
                    a1 = 0.0
                    a2 = 0.0
                    cc = c[n, k]
                    for j in range(nr):
                        z = D[i, j] - cc
                        q = z * z * iV
                        if q < 60.0:
                            g = wr[i, j] * math.exp(-0.5 * q) * pre
                            a0 += g
                            a1 += g * z * iV
                            a2 += g * (q - 1.0) * iV * 0.5
                    A0[n, k] = a0
                    A1[n, k] = a1
                    A2[n, k] = a2
                    L += e * W[n, k] * a0
            if L < 1e-300:
                L = 1e-300
            tot[ch] += math.log(L)
            iL = 1.0 / L
            for n in range(lo, hi + 1):
                e = ee[n] * iL
                for k in range(K):
                    Gc[ch, n, k] += e * W[n, k] * A1[n, k]
                    Gv[ch, n, k] += e * W[n, k] * A2[n, k]
                    GW[ch, n, k] += e * A0[n, k]
    return tot.sum(), Gc.sum(axis=0), Gv.sum(axis=0), GW.sum(axis=0)


@nb.njit(parallel=True, fastmath=True)
def norm_ll(R, mur, mlim, s2grid, c, v, W):
    """Selection normalisation for each mag_err^2 grid value, with gradients."""
    ne = c.shape[0]
    ng = s2grid.shape[0]
    nq = R.shape[0]
    Nrm = np.zeros(ng)
    K = c.shape[1]
    Gc = np.zeros((ng, ne, K))
    Gv = np.zeros((ng, ne, K))
    GW = np.zeros((ng, ne, K))
    i2 = 1.0 / math.sqrt(2.0)
    i2p = 1.0 / math.sqrt(2.0 * math.pi)
    for g in nb.prange(ng):
        for n in range(ne):
            for k in range(K):
                V = v[n, k] + s2grid[g]
                isd = 1.0 / math.sqrt(V)
                cc = mlim - c[n, k]
                s0 = 0.0
                s1 = 0.0
                s2 = 0.0
                for q in range(nq):
                    u = (cc - mur[q]) * isd
                    if u > -8.0:
                        P = 0.5 * math.erfc(-u * i2)
                        ph = i2p * math.exp(-0.5 * u * u) if u < 8.0 else 0.0
                        s0 += R[q] * P
                        s1 += R[q] * ph
                        s2 += R[q] * ph * u
                Nrm[g] += W[n, k] * s0
                GW[g, n, k] = s0
                Gc[g, n, k] = -W[n, k] * s1 * isd
                Gv[g, n, k] = -W[n, k] * s2 * 0.5 / V
    return Nrm, Gc, Gv, GW


class Model:
    def __init__(self, df, sv_info):
        cz = df["cz"].to_numpy(float)
        m = df["mag"].to_numpy(float)
        self.sm = df["mag_err"].to_numpy(float)
        self.w = df["logw"].to_numpy(float)
        self.sw = df["logw_err"].to_numpy(float)
        self.m = m
        self.cz = cz
        self.N = len(cz)
        self.mlim = float(sv_info["mag_limit"])
        czmin = float(sv_info["cz_min"])
        czmax = float(sv_info["cz_max"])
        sv = float(sv_info["sigma_v"])
        self.sv = sv
        # r nodes per galaxy
        x = np.linspace(-3.6, 3.6, NR)
        r = cz[:, None] + sv * x[None, :]
        ok = r > 1.0
        rs = np.where(ok, r, 1.0)
        self.D = m[:, None] - (5.0 * np.log10(rs) + 15.0)
        # scale r^2 by cz^2 for conditioning (constant, does not matter)
        self.wr = np.where(ok, (rs / cz[:, None]) ** 2 * np.exp(-0.5 * x[None, :] ** 2), 0.0) * (x[1] - x[0])
        self.const = np.sum(2.0 * np.log(cz))
        # eta nodes
        lo = self.w.min() - 0.12
        hi = self.w.max() + 0.12
        self.ne = int(math.ceil((hi - lo) / DETA)) + 1
        self.eta0 = lo
        self.eta = lo + DETA * np.arange(self.ne)
        hi = self.eta[-1]
        # knots
        self.kphi = np.linspace(lo, hi, 16)
        self.nphi = len(self.kphi)
        q = np.quantile(self.w, [0.03, 0.97])
        self.ks = np.array([min(q[0], 2.2), 2.35, 2.55, 2.75, max(q[1], 2.9)])
        self.kp = np.array([2.3, 2.55, 2.8])
        # norm grids
        rlo = max(1.0, czmin - 6.0 * sv)
        rhi = czmax + 6.0 * sv
        nq = 500
        rq = np.linspace(rlo, rhi, nq)
        dr = rq[1] - rq[0]
        pcz = ndtr((czmax - rq) / sv) - ndtr((czmin - rq) / sv)
        scale = np.exp(self.const / self.N)  # geometric-mean cz^2 for conditioning
        self.R = rq ** 2 * pcz * dr / scale / (sv * SQ2PI) * DETA
        self.mur = 5.0 * np.log10(rq) + 15.0
        s2 = self.sm ** 2
        self.s2grid = np.linspace(s2.min(), s2.max() + 1e-12, 5)
        pos = (s2 - self.s2grid[0]) / (self.s2grid[1] - self.s2grid[0])
        i0 = np.clip(np.floor(pos).astype(int), 0, 3)
        fr = pos - i0
        A = np.zeros(5)
        np.add.at(A, i0, 1.0 - fr)
        np.add.at(A, i0 + 1, fr)
        self.A = A
        # per-galaxy constants so that L_i is a proper density (up to constants)
        self.bounds = np.linspace(0, self.N, NCH + 1).astype(np.int64)
        K = self.K = 3
        self.i_ls = 2
        self.i_lw = 2 + 5 * K
        self.i_dl = self.i_lw + 3 * (K - 1)
        self.i_phi = self.i_dl + 3 * (K - 1)
        self.npar = self.i_phi + self.nphi
        self.lam = 2.0
        self.tau = float(os.environ.get('TF_TAU', '0.3'))

    # ---- parameter mapping
    def shape_at(self, th, eta):
        """scales (K,n), weights (K,n), zero-mean offsets (K,n) at eta."""
        K = self.K
        eta = np.atleast_1d(np.asarray(eta, float))
        ls = np.stack([np.interp(eta, self.ks, th[self.i_ls + 5 * k: self.i_ls + 5 * k + 5]) for k in range(K)])
        lw = [np.zeros_like(eta)] + [np.interp(eta, self.kp, th[self.i_lw + 3 * k: self.i_lw + 3 * k + 3]) for k in range(K - 1)]
        lw = np.stack(lw)
        lw = lw - lw.max(axis=0)
        pi = np.exp(lw)
        pi = pi / pi.sum(axis=0)
        sc = np.exp(ls.mean(axis=0))
        o = [np.zeros_like(eta)] + [sc * np.interp(eta, self.kp, th[self.i_dl + 3 * k: self.i_dl + 3 * k + 3]) for k in range(K - 1)]
        o = np.stack(o)
        o = o - (pi * o).sum(axis=0)
        return np.exp(ls), pi, o

    def nodes(self, th):
        eta = self.eta
        sd, pi, o = self.shape_at(th, eta)
        base = th[0] + th[1] * (eta - 2.5)
        phi = np.exp(np.interp(eta, self.kphi, th[self.i_phi:]))
        c = np.ascontiguousarray((base[None, :] + o).T)
        v = np.ascontiguousarray((sd ** 2).T)
        W = np.ascontiguousarray((phi[None, :] * pi).T)
        return c, v, W

    def jac(self, th):
        ne = self.ne
        J = np.zeros((self.npar, 3, ne, self.K))
        for q in range(self.npar):
            h = 1e-5
            tp = th.copy(); tp[q] += h
            tm = th.copy(); tm[q] -= h
            cp, vp, Wp = self.nodes(tp)
            cm, vm, Wm = self.nodes(tm)
            J[q, 0] = (cp - cm) / (2 * h)
            J[q, 1] = (vp - vm) / (2 * h)
            J[q, 2] = (Wp - Wm) / (2 * h)
        return J

    def fg(self, th):
        c, v, W = self.nodes(th)
        ll, Gc, Gv, GW = gal_ll(self.D, self.wr, self.w, self.sw, self.sm ** 2,
                                self.eta0, DETA, c, v, W, self.bounds)
        Nrm, Hc, Hv, HW = norm_ll(self.R, self.mur, self.mlim, self.s2grid, c, v, W)
        # galaxy term lacks the 1/sw factor etc. (constants); fine.
        f = -(ll - np.sum(self.A * np.log(Nrm)))
        wgt = self.A / Nrm
        Gc = Gc - np.tensordot(wgt, Hc, 1)
        Gv = Gv - np.tensordot(wgt, Hv, 1)
        GW = GW - np.tensordot(wgt, HW, 1)
        J = self.jac(th)
        g = -(np.tensordot(J[:, 0], Gc, 2) + np.tensordot(J[:, 1], Gv, 2)
              + np.tensordot(J[:, 2], GW, 2))
        # penalties on log phi: third differences + pin mean
        ip = self.i_phi
        lp = th[ip:]
        d3 = np.diff(lp, 3)
        f += self.lam * np.sum(d3 ** 2) + 0.5 * np.mean(lp) ** 2
        Dm = np.diff(np.eye(self.nphi), 3, axis=0)
        g[ip:] += 2 * self.lam * Dm.T @ d3 + np.mean(lp) / self.nphi
        # weak shape-constancy prior across eta knots (scale ratios, weights, offsets)
        if self.tau > 0:
            K = self.K
            it2 = 1.0 / self.tau ** 2
            D5 = np.diff(np.eye(5), axis=0)
            D3 = np.diff(np.eye(3), axis=0)
            for k in range(1, K):
                s0 = slice(self.i_ls, self.i_ls + 5)
                sk = slice(self.i_ls + 5 * k, self.i_ls + 5 * k + 5)
                dr = np.diff(th[sk] - th[s0])
                f += 0.5 * it2 * np.sum(dr ** 2)
                gg = it2 * D5.T @ dr
                g[sk] += gg
                g[s0] -= gg
            for i0, sc in ((self.i_lw, 1.0), (self.i_dl, 0.5)):
                for k in range(K - 1):
                    sl = slice(i0 + 3 * k, i0 + 3 * k + 3)
                    dd = np.diff(th[sl]) / sc
                    f += 0.5 * it2 * np.sum(dd ** 2)
                    g[sl] += it2 * D3.T @ dd / sc
        return f / self.N, g / self.N

    def init(self, dsep=0.0):
        Mo = self.m - (5 * np.log10(self.cz) + 15)
        # inverse regression  w = al + be * M
        be, al = np.polyfit(Mo, self.w, 1)
        b = 1.0 / be
        b = float(np.clip(b, -15.0, -2.0))
        a = float(np.median(Mo - b * (self.w - 2.5))) + 0.1
        th = np.zeros(self.npar)
        th[0], th[1] = a, b
        K = self.K
        for k, sv0 in enumerate((0.3, 0.18, 0.55)[:K]):
            th[self.i_ls + 5 * k: self.i_ls + 5 * k + 5] = math.log(sv0)
        th[self.i_lw: self.i_dl] = 0.0
        th[self.i_dl: self.i_phi] = dsep
        h, edges = np.histogram(self.w, bins=40, range=(self.kphi[0], self.kphi[-1]))
        cen = 0.5 * (edges[1:] + edges[:-1])
        lh = np.log(np.maximum(np.convolve(h, np.ones(3) / 3, mode="same"), 0.3))
        lph = np.interp(self.kphi, cen, lh)
        th[self.i_phi:] = lph - lph.mean()
        return th

    def bounds_list(self):
        bd = [(-30.0, -10.0), (-20.0, -1.0)]
        K = self.K
        bd += [(math.log(0.04), math.log(1.5))] * (5 * K)
        bd += [(-4.0, 4.0)] * (3 * (K - 1))
        bd += [(-4.0, 4.0)] * (3 * (K - 1))
        bd += [(-40.0, 40.0)] * self.nphi
        return bd

    def fit(self, th0, maxiter=1500, deadline=None):
        state = {"x": th0.copy(), "f": np.inf}

        class _Stop(Exception):
            pass

        def fun(th):
            f, g = self.fg(th)
            if f < state["f"]:
                state["f"] = f
                state["x"] = th.copy()
            if deadline is not None and time.time() > deadline:
                raise _Stop()
            return f, g

        try:
            res = minimize(fun, th0, jac=True, method="L-BFGS-B", bounds=self.bounds_list(),
                           options=dict(maxiter=maxiter, maxfun=int(maxiter * 1.3), ftol=1e-12,
                                        gtol=1e-6, maxcor=40))
            nit = res.nit
        except _Stop:
            nit = -1
        return state["x"], state["f"], nit

    def quantiles(self, th, etas=(2.35, 2.55, 2.75), qs=(0.1, 0.9)):
        out = []
        for e in etas:
            sd, pi, o = self.shape_at(th, e)
            sd, pi, o = sd[:, 0], pi[:, 0], o[:, 0]
            row = []
            for q in qs:
                f = lambda x: float(np.sum(pi * ndtr((x - o) / sd))) - q
                row.append(float(brentq(f, -20.0, 20.0, xtol=1e-7)))
            out.append(row)
        return out


def run(data_dir, tmax=400.0, verbose=False, nstart=1):
    t0 = time.time()
    df = pd.read_csv(os.path.join(data_dir, "galaxies.csv"))
    with open(os.path.join(data_dir, "survey.json")) as fh:
        info = json.load(fh)
    mod = Model(df, info)
    starts = (0.0,) if nstart == 1 else (0.0, 0.35, -0.35)
    best = None
    for dsep in starts:
        th0 = mod.init(dsep)
        x, f, nit = mod.fit(th0, deadline=t0 + tmax)
        if verbose:
            print("start", dsep, "f", f, "nit", nit, "t", round(time.time() - t0, 1),
                  x[:2], np.round(mod.quantiles(x), 3).tolist(), file=sys.stderr)
        if best is None or f < best[1]:
            best = (x, f)
    th = best[0]
    out = {"zero_point": float(th[0]), "slope": float(th[1]),
           "scatter_quantiles": mod.quantiles(th)}
    return out, mod, th


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    out, _, _ = run(args.data_dir, verbose=args.verbose)
    with open(args.output, "w") as fh:
        json.dump(out, fh)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Structurally independent correct method for selective-publication-mean-effect (#381775).

Written separately from the reference (solution/estimate.py); it shares no code with it and uses a
different model class for both functions and different numerics:

  G   an exponential-family density on a fixed grid of true effects over [-3, 3] (the support
      the instruction states): log g(theta) is a polynomial of degree D in theta (Legendre basis),
      D = 2 .. 6 (Efron's g-modeling). D = 2 is a (discretised) normal; higher degrees add skew,
      shoulders and bimodality. The reference uses a mixture of C normal components instead.
      The polynomial basis spans the part of the grid the data can reach (the published estimates'
      range, clipped to [-3, 3]); outside it g is zero.
  p   plateaus joined by R smooth transitions in t (R = 0 .. 3), each a normal CDF with free
      location and width (a narrow one is a step); kept within the stated bound (p >= 0.1 max p,
      with slack 0.08) by a penalty.
  Z   Z(s) = sum_k g_k E[p(theta_k / s + e)], e ~ N(0, 1), computed numerically: p is sampled on a
      fine t grid, convolved with the normal density by FFT, and read off at theta_k / s on nodes
      in log s (linear interpolation in log s). The reference uses a closed form for Z.

The likelihood of a published study is p(t) m(y | s) / Z(s), m = G convolved with N(0, s^2).
Structures (D, R) are fitted by L-BFGS-B with analytic gradients, diagonal by diagonal of D + R until
a diagonal brings no BIC improvement: a higher degree starts from the lower degree's fit (the family
is nested), a new transition from screened insertions at fixed locations. The structure with the
smallest BIC (D + 3R parameters) is kept; the estimate is the mean of the fitted G.

Usage: python3 logpoly_comparator.py --data-dir <DIR> --output <FILE> [--verbose]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
from numpy.polynomial import legendre  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.signal import fftconvolve  # noqa: E402
from scipy.special import ndtr  # noqa: E402

THETA = np.linspace(-3.0, 3.0, 121)          # grid of true effects (step 0.05)
D_MIN, D_MAX, R_MAX = 2, 7, 3
FLOOR = 0.08                                 # stated bound 0.1, with slack
PEN_W = 1e5
H_T = 0.01                                   # step of the t grid for the convolution
KERNEL = np.exp(-0.5 * np.arange(-8.0, 8.0 + H_T / 2, H_T) ** 2) / np.sqrt(2 * np.pi) * H_T
N_NODES = 80


def npdf(x):
    return np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)


class LogPolyModel:
    def __init__(self, y, s):
        self.y, self.s, self.t = y, s, y / s
        self.n = len(y)
        # m(y_i | s_i) = F[i] @ g
        lo, hi = np.quantile(y, [0.001, 0.999])
        self.sup = (THETA >= max(-3.0, lo - 0.1)) & (THETA <= min(3.0, hi + 0.1))
        self.th = THETA[self.sup]
        self.F = np.exp(-0.5 * ((y[:, None] - self.th[None, :]) / s[:, None]) ** 2) / (s[:, None] * np.sqrt(2 * np.pi))
        # nodes in log s; linear interpolation weights from nodes to studies
        ln = np.linspace(np.log(s.min()) - 1e-9, np.log(s.max()) + 1e-9, N_NODES)
        self.sn = np.exp(ln)
        pos = (np.log(s) - ln[0]) / (ln[1] - ln[0])
        self.j0 = np.clip(np.floor(pos).astype(int), 0, N_NODES - 2)
        self.fr = pos - self.j0
        # t grid covering every theta_k / s_n and every observed t, plus the kernel half-width
        a = self.th[None, :] / self.sn[:, None]
        lo = min(a.min(), self.t.min()) - 9.0
        hi = max(a.max(), self.t.max()) + 9.0
        self.tg = np.arange(lo, hi + H_T, H_T)
        self.a = a                                     # nodes x grid
        self.ai = (a - self.tg[0]) / H_T               # fractional index into the t grid
        self.basis = {}

    def B(self, D):
        if D not in self.basis:
            x = 2.0 * (self.th - self.th[0]) / (self.th[-1] - self.th[0]) - 1.0
            self.basis[D] = np.stack([legendre.legval(x, np.eye(D + 1)[j]) for j in range(1, D + 1)], axis=1)
        return self.basis[D]

    def g_of(self, beta, D):
        eta = self.B(D) @ beta
        e = np.exp(eta - eta.max())
        return e / e.sum()

    @staticmethod
    def split(x, D, R):
        beta = x[:D]
        lam, m, lw = x[D:D + R], x[D + R:D + 2 * R], x[D + 2 * R:D + 3 * R]
        return beta, lam, m, lw

    @staticmethod
    def p_and_grads(t, lam, m, lw):
        """p(t) and dp/d(lam, m, log w) for p = L0 + sum_r (L_r - L_{r-1}) sigmoid((t - m_r) / w_r),
        L_R = 1, L_r = exp(lam_r)."""
        R = len(lam)
        if R == 0:
            return np.ones_like(t), np.zeros((len(t), 0))
        L = np.concatenate([np.exp(lam), [1.0]])
        Dl = np.diff(L)
        w = np.exp(lw)
        u = (t[:, None] - m[None, :]) / w[None, :]
        sg = ndtr(u)
        p = L[0] + sg @ Dl
        sge = np.concatenate([np.zeros((len(t), 1)), sg], axis=1)      # sigmoid_0 := 0 for L0 term
        # dp/dL_r = sg_r(prev) ... with p = L0 (1 - sg_1) + sum_{r=1}^{R-1} L_r (sg_r - sg_{r+1}) + L_R sg_R
        cols = []
        for r in range(R):
            left = 1.0 if r == 0 else sge[:, r]
            cols.append((left - sg[:, r]) if r > 0 else (1.0 - sg[:, 0]))
        dL = np.stack(cols, axis=1) * L[None, :R]                     # chain to lam
        ds = npdf(u)
        dm = -ds * Dl[None, :] / w[None, :]
        dlw = -ds * u * Dl[None, :]
        return p, np.concatenate([dL, dm, dlw], axis=1)

    def bounds(self, D, R):
        return ([(-60.0, 60.0)] * D + [(np.log(FLOOR), np.log(1.0 / FLOOR))] * R + [(-6.0, 9.0)] * R
                + [(np.log(0.04), np.log(4.0))] * R)

    def nll(self, x, D, R):
        beta, lam, m, lw = self.split(x, D, R)
        B = self.B(D)
        g = self.g_of(beta, D)
        Bc = B - g @ B                                   # d log g_k / d beta
        mi = self.F @ g
        if mi.min() <= 1e-300:
            return 1e12, np.zeros_like(x)
        pi, dpi = self.p_and_grads(self.t, lam, m, lw)
        if pi.min() <= 1e-9:
            return 1e12, np.zeros_like(x)
        # Z on the nodes: H = p * phi on the t grid, read at theta_k / s_n
        pg, dpg = self.p_and_grads(self.tg, lam, m, lw)
        npar_p = dpg.shape[1]
        stack = np.concatenate([pg[:, None], dpg], axis=1)
        H = np.stack([fftconvolve(np.pad(stack[:, c], len(KERNEL) // 2, mode="edge"), KERNEL, mode="valid")
                      for c in range(stack.shape[1])], axis=1)            # grid x (1 + npar_p)
        i0 = np.clip(np.floor(self.ai).astype(int), 0, len(self.tg) - 2)
        f = self.ai - i0
        Hk = H[i0] * (1 - f)[..., None] + H[i0 + 1] * f[..., None]       # nodes x theta x (1 + npar_p)
        Zn = Hk[:, :, 0] @ g                                              # nodes
        dZn_beta = Hk[:, :, 0] @ (g[:, None] * Bc)                        # nodes x D
        dZn_p = np.einsum("nkc,k->nc", Hk[:, :, 1:], g)                   # nodes x npar_p
        w0, w1 = 1 - self.fr, self.fr
        Zi = Zn[self.j0] * w0 + Zn[self.j0 + 1] * w1
        if Zi.min() <= 1e-12:
            return 1e12, np.zeros_like(x)
        ll = np.log(pi).sum() + np.log(mi).sum() - np.log(Zi).sum()
        q = 1.0 / Zi
        qn = np.bincount(self.j0, q * w0, N_NODES) + np.bincount(self.j0 + 1, q * w1, N_NODES)
        g_beta = (self.F.T @ (1.0 / mi)) @ (g[:, None] * Bc) - qn @ dZn_beta
        g_p = (dpi / pi[:, None]).sum(axis=0) - qn @ dZn_p if npar_p else np.zeros(0)
        grad = -np.concatenate([g_beta, g_p])
        f_val = -ll
        if R > 0:                                                         # bound p >= FLOOR max p
            top = int(np.argmax(pg))
            short = FLOOR * pg[top] - pg
            if short.max() > 0:
                sh = np.maximum(short, 0.0)
                f_val += PEN_W * float(sh @ sh)
                grad[D:] += 2 * PEN_W * (sh @ (FLOOR * dpg[top][None, :] - dpg))
        return f_val, grad

    def fit(self, x0, D, R, maxiter=500):
        bnd = self.bounds(D, R)
        x = np.clip(np.asarray(x0, float), [b[0] for b in bnd], [b[1] for b in bnd])
        f = self.nll(x, D, R)[0]
        if f >= 1e11:
            return x, -np.inf
        for _ in range(3):
            res = minimize(self.nll, x, args=(D, R), jac=True, method="L-BFGS-B", bounds=bnd,
                           options=dict(maxiter=maxiter, maxfun=3 * maxiter, ftol=1e-13, gtol=1e-6, maxcor=20))
            if res.fun < f:
                x, f = res.x, res.fun
            if res.status != 2:
                break
        return x, -f

    def mean(self, x, D):
        return float(self.g_of(x[:D], D) @ self.th)


def normal_start(mod, y, s):
    """Coefficients of log N(mu, tau2) in the degree-2 basis (exact: log of a normal is quadratic)."""
    w = 1.0 / s ** 2
    mu = float(np.sum(w * y) / w.sum())
    tau2 = max(0.01, float(np.sum(w * ((y - mu) ** 2 - s ** 2)) / w.sum()))
    B = mod.B(2)
    A = np.column_stack([np.ones(len(mod.th)), B])
    coef = np.linalg.lstsq(A, -0.5 * (mod.th - mu) ** 2 / tau2, rcond=None)[0]
    return coef[1:]


def add_degree(x, D, R):
    return np.concatenate([x[:D], [0.0], x[D:]])


def add_transition(x, D, R):
    """Starts with one more transition, inserted at fixed locations of t (two widths, up or down)."""
    beta, lam, m, lw = LogPolyModel.split(x, D, R)
    o = np.argsort(m)
    lam, m, lw = lam[o], m[o], lw[o]
    L = np.concatenate([np.exp(lam), [1.0]])
    out = []
    for m0 in (-2.5, -1.5, -0.5, 0.5, 1.0, 1.65, 2.0, 2.6, 3.5):
        k = int(np.sum(m < m0))
        for ratio in (0.5, 2.0):
            for w0 in (0.08, 0.6):
                L2 = np.insert(L, k, L[k] * ratio)
                L2 = L2 / L2[-1]
                if L2.max() > 1.0 / FLOOR or L2.min() < FLOOR:
                    continue
                out.append(np.concatenate([beta, np.log(L2[:-1]), np.insert(m, k, m0), np.insert(lw, k, np.log(w0))]))
    return out


_STATE = {}                    # model and fits so far, inherited by forked workers


def _fit_cell(cell):
    D, R = cell
    mod, sub, fits = _STATE["mod"], _STATE["sub"], _STATE["fits"]
    cands = []
    if (D - 1, R) in fits:
        cands.append(mod.fit(add_degree(fits[(D - 1, R)][0], D - 1, R), D, R))
    if (D, R - 1) in fits:
        scr = [sub.fit(x0, D, R, maxiter=25) for x0 in add_transition(fits[(D, R - 1)][0], D, R - 1)]
        scr = sorted([c for c in scr if np.isfinite(c[1])], key=lambda c: -c[1])[:3]
        cands += [mod.fit(c[0], D, R) for c in scr]
    cands = [c for c in cands if np.isfinite(c[1])]
    return max(cands, key=lambda c: c[1]) if cands else None


def estimate(y, s, verbose=False, workers=1):
    t0 = time.time()
    mod = LogPolyModel(y, s)
    sub = LogPolyModel(y[::4], s[::4])
    cost = np.log(len(y))
    bic_of = lambda k, ll: -2 * ll + (k[0] + 3 * k[1]) * cost
    fits = {}
    _STATE.update(mod=mod, sub=sub, fits=fits)
    fits[(2, 0)] = mod.fit(normal_start(mod, y, s), 2, 0)
    best = bic_of((2, 0), fits[(2, 0)][1])
    for diag in range(D_MIN + 1, D_MAX + R_MAX + 1):
        cells = [(D, diag - D) for D in range(D_MIN, D_MAX + 1) if 0 <= diag - D <= R_MAX]
        if workers > 1 and len(cells) > 1 and hasattr(os, "fork"):
            with mp.get_context("fork").Pool(min(workers, len(cells))) as pool:
                res = pool.map(_fit_cell, cells, chunksize=1)
        else:
            res = [_fit_cell(c) for c in cells]
        for c, r in zip(cells, res):
            if r is not None:
                fits[c] = r
        new_best = min(bic_of(k, v[1]) for k, v in fits.items())
        if new_best >= best - 1e-9:
            break
        best = new_best
    bic = {k: bic_of(k, v[1]) for k, v in fits.items()}
    D, R = min(bic, key=bic.get)
    est = mod.mean(fits[(D, R)][0], D)
    rec = dict(D=D, R=R, bic={"%d,%d" % k: round(float(v), 2) for k, v in sorted(bic.items())},
               means={"%d,%d" % k: round(mod.mean(v[0], k[0]), 4) for k, v in sorted(fits.items())},
               seconds=round(time.time() - t0, 1))
    if verbose:
        print(json.dumps(rec), file=sys.stderr)
    return est, rec


def read_studies(data_dir):
    path = Path(data_dir) / "studies.csv"
    header = path.read_text(encoding="utf-8").splitlines()[0].split(",")
    cols = {h.strip(): i for i, h in enumerate(header)}
    rows = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return rows[:, cols["estimate"]].astype(float), rows[:, cols["std_error"]].astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    y, s = read_studies(args.data_dir)
    est, _ = estimate(y, s, verbose=True, workers=2)
    Path(args.output).write_text(json.dumps({"mean_effect": est}) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Reference estimator for selective-publication-mean-effect.

Model of a published study (estimate y, standard error s, t = y / s):
    density(y | s, published) = p(t) m(y | s) / Z(s),
    m(. | s) = G convolved with N(0, s^2),   Z(s) = E[p(T) | s],
where G is the distribution of true effects over all studies run and p the publication
probability. Neither form is given, so both are chosen from the data:

  G   a mixture of C normal components (C = 1 .. 4);
  p   plateaus joined by R rises or falls of free location and width (R = 0 .. 3), each a normal
      CDF in t; a width at its lower limit is a step. p is kept within the stated bound
      (never below one tenth of its maximum).

Every structure (C, R) is fitted by maximum likelihood, started from its two simpler neighbours
(a component split in two, or a ramp inserted), diagonal by diagonal of C + R until a whole
diagonal brings no improvement; the structure with the smallest BIC is kept. The estimate is the
mean of the fitted G.

Usage: python3 estimate.py --data-dir <DIR> --output <FILE>
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

# The fits are small matrix products; one BLAS thread per process is fastest, and the search runs
# two processes. Set before numpy is imported.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
from scipy import sparse  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.special import ndtr  # noqa: E402
from scipy.stats import chi2  # noqa: E402

SQ2PI = np.sqrt(2.0 * np.pi)
C_MAX, R_MAX = 4, 3
RATIO_FLOOR = 0.08            # stated bound on p is 0.1 of its maximum; a little slack
LAM_LO, LAM_HI = np.log(RATIO_FLOOR), np.log(1.0 / RATIO_FLOOR)
W_LO, W_HI = 0.05, 4.0
SEARCH_ITER, SCREEN_ITER = 400, 20   # L-BFGS iterations per candidate fit / per screened start
BOUND_WEIGHT = 1e5            # weight of the squared violation of the bound on p
T_GUARD = np.concatenate([[-1e6], np.linspace(-12.0, 16.0, 113), [1e6]])


def phi(x):
    return np.exp(-0.5 * x * x) / SQ2PI


def interp_matrix(s, n_nodes):
    """Nodes equally spaced in log s and the cubic Lagrange operator from the nodes to the studies.
    Z(s) is smooth in s, so it is computed on the nodes only."""
    ln = np.linspace(np.log(s.min()) - 1e-9, np.log(s.max()) + 1e-9, n_nodes)
    h = ln[1] - ln[0]
    xq = (np.log(s) - ln[0]) / h
    k = np.clip(np.floor(xq).astype(int), 1, n_nodes - 3)
    u = xq - k
    wts = np.stack([-u * (u - 1) * (u - 2) / 6, (u + 1) * (u - 1) * (u - 2) / 2,
                    -(u + 1) * u * (u - 2) / 2, (u + 1) * u * (u - 1) / 6], axis=1)
    rows = np.repeat(np.arange(len(s)), 4)
    cols = (k[:, None] + np.arange(-1, 3)[None, :]).ravel()
    return np.exp(ln), sparse.csr_matrix((wts.ravel(), (rows, cols)), shape=(len(s), n_nodes))


class Model:
    """Likelihood of (C, R). Parameters, in order: C-1 mixture logits, C means, C log sds,
    R log levels L_0..L_{R-1} (L_R = 1), R locations, R log widths;
    p(t) = L_0 + sum_r (L_r - L_{r-1}) Phi((t - m_r) / w_r)."""

    def __init__(self, y, s, n_nodes=96, w_hi=W_HI):
        self.y, self.s, self.t, self.K = y, s, y / s, len(y)
        self.w_hi = w_hi
        self.sn, self.W = interp_matrix(s, n_nodes)
        self.WT = self.W.T.tocsr()

    @staticmethod
    def split(x, C, R):
        i = 0
        al = np.concatenate([x[i:i + C - 1], [0.0]]); i += C - 1
        mu = x[i:i + C]; i += C
        lt = x[i:i + C]; i += C
        lam = x[i:i + R]; i += R
        m = x[i:i + R]; i += R
        return al, mu, lt, lam, m, x[i:i + R]

    def bounds(self, C, R):
        return ([(-8.0, 8.0)] * (C - 1) + [(-3.0, 3.0)] * C + [(np.log(0.005), np.log(2.0))] * C
                + [(LAM_LO, LAM_HI)] * R + [(-6.0, 9.0)] * R
                + [(np.log(W_LO), np.log(self.w_hi))] * R)

    def p_curve(self, x, C, R, tg):
        lam, m, lw = self.split(x, C, R)[3:]
        if R == 0:
            return np.ones_like(tg)
        L = np.concatenate([np.exp(lam), [1.0]])
        return L[0] + ndtr((tg[:, None] - m[None, :]) / np.exp(lw)[None, :]) @ np.diff(L)

    def nll(self, x, C, R):
        """Negative log-likelihood and its gradient."""
        y, s, t, sn = self.y, self.s, self.t, self.sn
        al, mu, lt, lam, m, lw = self.split(x, C, R)
        e = np.exp(al - al.max()); pi = e / e.sum()
        tau = np.exp(lt)
        v2 = tau[None, :] ** 2 + s[:, None] ** 2
        v = np.sqrt(v2)
        r = (y[:, None] - mu[None, :]) / v
        n = np.exp(-0.5 * r * r) / (v * SQ2PI)
        N = n @ pi
        S = len(sn)
        if R > 0:
            L = np.concatenate([np.exp(lam), [1.0]]); D = np.diff(L)
            w = np.exp(lw)
            pen, gpen = self.bound_penalty(L, D, m, w, R)
            u = (t[:, None] - m[None, :]) / w[None, :]
            Phu = ndtr(u)
            P = L[0] + Phu @ D
            d2 = w[None, None, :] ** 2 + 1.0 + (tau[None, :] ** 2 / sn[:, None] ** 2)[:, :, None]
            d = np.sqrt(d2)
            a = (mu[None, :, None] / sn[:, None, None] - m[None, None, :]) / d
            Pha = ndtr(a)
            z = L[0] + Pha @ D
        else:
            P = np.ones(self.K); z = np.ones((S, C)); pen = 0.0
        Z = self.W @ (z @ pi)
        if P.min() <= 1e-9 or Z.min() <= 1e-12 or N.min() <= 1e-290 or not np.isfinite(N).all():
            return 1e12, np.zeros_like(x)
        ll = np.sum(np.log(P)) + np.sum(np.log(N)) - np.sum(np.log(Z))
        gN = 1.0 / N; q = self.WT @ (1.0 / Z)
        g = [(pi * (n.T @ gN - z.T @ q))[:C - 1]]
        if R > 0:
            pa = phi(a)
            dz_dmu = (pa / d) @ D / sn[:, None]
            dz_dtau = -((pa * a / d2) @ D) * tau[None, :] / sn[:, None] ** 2
        else:
            dz_dmu = np.zeros((S, C)); dz_dtau = dz_dmu
        g.append(pi * ((n * r / v).T @ gN - dz_dmu.T @ q))
        dn_dtau = n * (r * r - 1.0) / v2 * tau[None, :]
        g.append(tau * pi * (dn_dtau.T @ gN - dz_dtau.T @ q))
        if R > 0:
            gP = 1.0 / P
            Phu_e = np.concatenate([np.ones((self.K, 1)), Phu], axis=1)
            Pha_e = np.concatenate([np.ones((S, C, 1)), Pha], axis=2)
            dP_dL = Phu_e[:, :R] - Phu_e[:, 1:]
            dZ_dL = np.einsum("kcr,c->kr", Pha_e[:, :, :R] - Pha_e[:, :, 1:], pi)
            g.append(L[:R] * (dP_dL.T @ gP - dZ_dL.T @ q))
            pu = phi(u)
            dP_dm = -pu * D[None, :] / w[None, :]
            dZ_dm = -np.einsum("kcr,c->kr", pa / d, pi) * D[None, :]
            g.append(dP_dm.T @ gP - dZ_dm.T @ q)
            dP_dw = -pu * u * D[None, :] / w[None, :]
            dZ_dw = -np.einsum("kcr,c->kr", pa * a / d2, pi) * D[None, :] * w[None, :]
            g.append(w * (dP_dw.T @ gP - dZ_dw.T @ q))
        grad = -np.concatenate(g)
        if pen > 0.0:
            grad[len(grad) - 3 * R:] += gpen
        return -ll + pen, grad

    @staticmethod
    def bound_penalty(L, D, m, w, R):
        """Squared shortfall of p below RATIO_FLOOR x its maximum, on a grid of t (with both
        limits), and its gradient with respect to (log levels, locations, log widths)."""
        ug = (T_GUARD[:, None] - m[None, :]) / w[None, :]
        Phg = ndtr(ug)
        pg = L[0] + Phg @ D
        i_top = int(np.argmax(pg))
        short = RATIO_FLOOR * pg[i_top] - pg
        if short.max() <= 0.0:
            return 0.0, None
        short = np.maximum(short, 0.0)
        Phg_e = np.concatenate([np.ones((len(pg), 1)), Phg], axis=1)
        pug = phi(ug)
        dp = np.concatenate([(Phg_e[:, :R] - Phg_e[:, 1:]) * L[None, :R],
                             -pug * D[None, :] / w[None, :], -pug * ug * D[None, :]], axis=1)
        gpen = 2.0 * BOUND_WEIGHT * (short @ (RATIO_FLOOR * dp[i_top][None, :] - dp))
        return BOUND_WEIGHT * float(short @ short), gpen

    def fit(self, C, R, x0, maxiter=1500):
        bnd = self.bounds(C, R)
        x0 = np.clip(np.asarray(x0, float), [b[0] for b in bnd], [b[1] for b in bnd])
        f = self.nll(x0, C, R)[0]
        if f >= 1e11:                                          # p not positive at the start
            return x0, -np.inf
        x = x0
        for _ in range(3):                                     # restart after a failed line search
            res = minimize(lambda z: self.nll(z, C, R), x, jac=True, method="L-BFGS-B", bounds=bnd,
                           options=dict(maxiter=maxiter, maxfun=3 * maxiter, ftol=1e-13, gtol=1e-6,
                                        maxcor=20))
            if res.fun < f:
                x, f = res.x, res.fun
            if res.status != 2:
                break
        return x, -f

    def mean(self, x, C, R):
        al, mu = self.split(x, C, R)[:2]
        e = np.exp(al - al.max())
        return float(e @ mu / e.sum())

    def fit_check(self, x, C, R, n_strata=5):
        """Observed against fitted counts of t in bins, within strata of the standard error.
        A diagnostic written to stderr; it does not change the estimate."""
        s, t = self.s, self.t
        al, mu, lt = self.split(x, C, R)[:3]
        e = np.exp(al - al.max()); pi = e / e.sum(); tau = np.exp(lt)
        edges = np.array([-3, -2, -1, 0, 1, 1.5, 2, 2.5, 3, 4, 6.0])
        hi = min(80.0, float(t.max()) + 4.0); lo = max(-60.0, float(t.min()) - 4.0)
        tg = np.concatenate([np.arange(lo, -4.0, 0.25), np.arange(-4.0, 7.0, 0.01),
                             np.arange(7.0, hi + 0.25, 0.25)])
        wq = np.gradient(tg)
        pg = self.p_curve(x, C, R, tg)
        binid = np.searchsorted(edges, tg, side="right")
        strata = np.searchsorted(np.quantile(s, np.linspace(0, 1, n_strata + 1)[1:-1]), s)
        obs_bin = np.searchsorted(edges, t, side="right")
        stat, cells = 0.0, 0
        for h in range(n_strata):
            sel = strata == h
            sh = s[sel]
            dens = np.zeros((int(sel.sum()), len(tg)))
            for c in range(C):
                sd = np.sqrt(1.0 + (tau[c] / sh) ** 2)
                dens += pi[c] * phi((tg[None, :] - (mu[c] / sh)[:, None]) / sd[:, None]) / sd[:, None]
            dens *= (pg * wq)[None, :]
            dens /= dens.sum(axis=1, keepdims=True)
            E = np.bincount(binid, weights=dens.sum(axis=0), minlength=len(edges) + 1)
            O = np.bincount(obs_bin[sel], minlength=len(edges) + 1)
            ok = E >= 5
            stat += float(np.sum((O[ok] - E[ok]) ** 2 / E[ok])); cells += int(ok.sum()) - 1
        df = max(1, cells - len(x))
        return stat, df, float(chi2.sf(stat, df))


def start_normal(y, s):
    """Starting values for one normal component and no selection: precision-weighted moments."""
    w = 1.0 / s**2
    mu = float(np.sum(w * y) / np.sum(w))
    tau2 = max(0.01, float(np.sum(w * ((y - mu) ** 2 - s**2)) / np.sum(w)))
    return [np.array([mu0, 0.5 * np.log(tau2)]) for mu0 in (mu, 0.0)]


def sort_ramps(mod, x, C, R):
    """Order the ramps by location, re-deriving the levels so that p(t) is unchanged."""
    if R < 2:
        return x
    al, mu, lt, lam, m, lw = mod.split(x, C, R)
    o = np.argsort(m)
    if np.all(o == np.arange(R)):
        return x
    L = np.concatenate([np.exp(lam), [1.0]])
    Ls = L[0] + np.concatenate([[0.0], np.cumsum(np.diff(L)[o])])
    if Ls.min() <= 1e-6:
        return x
    return np.concatenate([al[:-1], mu, lt, np.log(Ls[:-1]), m[o], lw[o]])


def split_starts(mod, x, C, R):
    """Starts for C + 1 components: each component of the current fit split in two."""
    al, mu, lt, lam, m, lw = mod.split(x, C, R)
    e = np.exp(al - al.max()); pi = e / e.sum(); tau = np.exp(lt)
    out = []
    for c in range(C):
        for shift, shrink in ((0.7, 0.75), (1.4, 0.5)):
            pi2 = np.concatenate([pi, [pi[c] / 2]]); pi2[c] /= 2
            mu2 = np.concatenate([mu, [mu[c] + shift * tau[c]]]); mu2[c] -= shift * tau[c]
            tau2 = np.concatenate([tau, [tau[c] * shrink]]); tau2[c] *= shrink
            al2 = np.log(pi2) - np.log(pi2[-1])
            out.append(np.concatenate([al2[:-1], mu2, np.log(tau2), lam, m, lw]))
    return out


def ramp_starts(mod, x, C, R):
    """Starts for R + 1 ramps: a ramp inserted at m0, splitting the plateau that holds there."""
    al, mu, lt, lam, m, lw = mod.split(sort_ramps(mod, x, C, R), C, R)
    L = np.concatenate([np.exp(lam), [1.0]])
    out = []
    for m0 in (-3.0, -2.0, -1.0, 0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
        k = int(np.sum(m < m0))
        for f in (np.exp(-0.7), np.exp(0.7)):
            for w0 in (0.1, 0.8):
                L2 = np.insert(L, k, L[k] * f)
                out.append(np.concatenate([al[:-1], mu, lt, np.log(L2[:-1]), np.insert(m, k, m0),
                                           np.insert(lw, k, np.log(w0))]))
    return out


_STATE = {}                    # model and fits so far, inherited by forked workers


def _fit_cell(cell):
    """Best fit of structure (C, R) started from its two simpler neighbours."""
    C, R = cell
    mod, sub, fits = _STATE["mod"], _STATE["sub"], _STATE["fits"]
    cands = []
    pg = fits.get((C - 1, R))
    if pg is not None:
        cands += [mod.fit(C, R, x0, SEARCH_ITER) for x0 in split_starts(mod, pg[0], C - 1, R)]
    pr = fits.get((C, R - 1))
    if pr is not None:                       # screen the ramp starts on a third of the studies
        scr = [sub.fit(C, R, x0, SCREEN_ITER) for x0 in ramp_starts(mod, pr[0], C, R - 1)]
        scr.sort(key=lambda c: -c[1])
        cands += [mod.fit(C, R, c[0], SEARCH_ITER) for c in scr[:3] if np.isfinite(c[1])]
    cands = [c for c in cands if np.isfinite(c[1])]
    return max(cands, key=lambda c: c[1]) if cands else None


def _map_cells(cells, workers):
    """The structures of one diagonal are independent given the previous diagonal, so they are
    fitted in parallel where fork is available. The results do not depend on the scheduling."""
    if workers > 1 and len(cells) > 1 and hasattr(os, "fork"):
        with mp.get_context("fork").Pool(min(workers, len(cells))) as pool:
            return pool.map(_fit_cell, cells, chunksize=1)
    return [_fit_cell(c) for c in cells]


def estimate(y, s, verbose=False, c_max=C_MAX, r_max=R_MAX, n_nodes=96, w_hi=W_HI, workers=1,
             penalty=None):
    """Returns (mean of the fitted G, record of the search). penalty is the cost of one parameter
    in the selection criterion; the default log K is BIC."""
    t0 = time.time()
    mod = Model(y, s, n_nodes, w_hi)
    cost = np.log(len(y)) if penalty is None else penalty
    bic_of = lambda C, R, ll: -2.0 * ll + (3 * C - 1 + 3 * R) * cost
    fits = {}
    _STATE["mod"], _STATE["fits"] = mod, fits
    _STATE["sub"] = Model(y[::3], s[::3], n_nodes, w_hi)
    cand = [mod.fit(1, 0, x0) for x0 in start_normal(y, s)]
    x, ll = max(cand, key=lambda c: c[1])
    fits[(1, 0)] = (x, ll, bic_of(1, 0, ll))
    best = fits[(1, 0)][2]
    for diag in range(2, c_max + r_max + 1):                   # structures with C + R = diag
        cells = [(C, diag - C) for C in range(1, c_max + 1) if 0 <= diag - C <= r_max]
        for (C, R), res in zip(cells, _map_cells(cells, workers)):
            if res is not None:
                fits[(C, R)] = (res[0], res[1], bic_of(C, R, res[1]))
        new_best = min(f[2] for f in fits.values())
        if new_best >= best - 1e-9:
            break
        best = new_best
    C, R = min(fits, key=lambda k: fits[k][2])
    x, ll = mod.fit(C, R, fits[(C, R)][0])                     # final polish of the chosen fit
    bic = bic_of(C, R, ll)
    stat, df, pv = mod.fit_check(x, C, R)
    rec = dict(C=C, R=R, loglik=float(ll), bic=float(bic), fit_check_p=pv,
               searched={"%d,%d" % k: round(float(v[2]), 2) for k, v in sorted(fits.items())},
               means={"%d,%d" % k: round(mod.mean(v[0], *k), 4) for k, v in sorted(fits.items())},
               seconds=round(time.time() - t0, 1))
    if verbose:
        print(json.dumps(rec), file=sys.stderr)
    return mod.mean(x, C, R), rec


def read_studies(data_dir):
    rows = np.loadtxt(Path(data_dir) / "studies.csv", delimiter=",", skiprows=1, ndmin=2)
    header = (Path(data_dir) / "studies.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    cols = {name.strip(): i for i, name in enumerate(header)}
    return rows[:, cols["estimate"]].astype(float), rows[:, cols["std_error"]].astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    y, s = read_studies(args.data_dir)
    est, _ = estimate(y, s, verbose=True, workers=2)
    Path(args.output).write_text(json.dumps({"mean_effect": est}) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

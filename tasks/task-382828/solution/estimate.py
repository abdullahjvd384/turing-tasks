"""Reference estimator for the forward Tully-Fisher relation from a flux-limited redshift survey.

Model (stated in the task): galaxies uniform in space; cz = r + v_pec with v_pec ~ N(0, sigma_v^2);
mu = 5 log10 r + 15; mag = M + mu + N(0, mag_err^2); logw = eta + N(0, logw_err^2); the catalogue
holds every galaxy with mag <= mag_limit and cz_min <= cz <= cz_max; the mean absolute magnitude
at true width eta is a + b (eta - 2.5); the distribution of the scatter about it is not given and
may change with eta; the line-width function p(eta) is not given.

Likelihood, conditional on each galaxy's cz (the cz selection acts on the conditioning variable):

  L_i = sum_k om_ik sum_c int p(eta) pi_c(eta) N(logw_i; eta, sx_i)
                        N(mag_i - mu_ik; a + b u + d_c(eta), sigma_c(eta)^2 + V_ik) d eta
        / sum_k om_ik sum_c int p(eta) pi_c(eta) Phi((mag_limit - mu_ik - a - b u - d_c(eta))
                        / sqrt(sigma_c(eta)^2 + V_ik)) d eta,       u = eta - 2.5,

where the distance nodes (mu_ik, om_ik, extra variance) represent p(r | cz) ∝ r^2 N(cz; r, sigma_v^2)
(homogeneous Malmquist prior): nearby galaxies get an explicit quadrature in r, distant ones a
moment-matched normal in mu whose variance is added to V_ik = mag_err_i^2 + var_k.
The scatter is a zero-mean mixture of two normal components (two galaxy populations): component 2
has fraction f(eta) and lies Delta mag fainter, so d_1 = -f Delta and d_2 = (1 - f) Delta keep the
mean at a + b (eta - 2.5) for every eta; both share sigma(eta) (log piecewise linear on 5 knots).
Nothing is assumed about how f changes with eta: its logit is piecewise linear on 17 knots 0.05 dex
apart (about the size of the line-width errors, the finest scale the data resolve), with a free
value at every knot, so the fraction can rise, fall or do both anywhere along the line-width axis.
The line-width function is flexible too (log p(eta) piecewise linear on 12 knots). A one-component
fit supplies the starting values. eta integrals use a 0.012-dex grid. The selection integral depends
on a galaxy only through (mag_limit - mu_ik, V_ik), so it is tabulated once per evaluation and
interpolated bilinearly (gradients flow through the table). Maximum likelihood by L-BFGS-B with
the analytic gradient; numba kernels run on two threads.
"""
import argparse
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np
import pandas as pd
from scipy import optimize

SQRT2 = math.sqrt(2.0)
INV_SQRT2PI = 1.0 / math.sqrt(2 * math.pi)
NTHREADS = 2
H_ETA = 0.012                      # eta grid spacing (dex); errors in logw are >= 0.012 dex
SCAT_KNOTS = (2.0, 2.2, 2.4, 2.6, 2.8)
FRAC_KNOTS = tuple(round(2.05 + 0.05 * k, 2) for k in range(17))      # 2.05 ... 2.85, 0.05 dex apart
N_PRIOR_KNOTS = 12
H_TABLE_L = 0.01                   # selection-table spacing in (limit - mu), mag
N_TABLE_V = 4                      # selection-table nodes in extra variance
FTOL = 1e-8                        # relative decrease of the objective at which L-BFGS-B stops
NEAR = 12.0                        # galaxies with cz < NEAR * sigma_v get an explicit r-quadrature
N_RNODES = 25

@nb.njit(nogil=True, cache=False)
def num_part(x, sx, m, off, nmu, nlom, nV, G, u, w, dm, sig2, a, b, i0, i1, gw, gd, gs2):
    """Numerator for galaxies i0..i1. Scatter component c at grid point g has weight w[c, g]
    (prior x mixing weight), mean offset dm[c, g] and variance sig2[c, g]. Accumulates the
    gradients of sum log num_i with respect to w, dm and sig2 into gw, gd, gs2 (C x NG)."""
    C = w.shape[0]; NG = G.shape[0]; h = G[1] - G[0]
    ll = 0.0
    KM = 0
    for i in range(i0, i1):
        if off[i + 1] - off[i] > KM:
            KM = off[i + 1] - off[i]
    buf = np.empty((KM, C, NG)); rbuf = np.empty((KM, C, NG)); vbuf = np.empty((KM, C, NG))
    for i in range(i0, i1):
        g0 = int(math.floor((x[i] - 6.5 * sx[i] - G[0]) / h)); g1 = int(math.ceil((x[i] + 6.5 * sx[i] - G[0]) / h)) + 1
        if g0 < 0:
            g0 = 0
        if g1 > NG:
            g1 = NG
        K = off[i + 1] - off[i]
        mx = -1e300
        for kk in range(K):
            k = off[i] + kk
            y = m[i] - nmu[k]
            for c in range(C):
                for g in range(g0, g1):
                    if w[c, g] <= 0.0:
                        buf[kk, c, g] = -1e300
                        continue
                    v = sig2[c, g] + nV[k]
                    r = y - a - b * u[g] - dm[c, g]
                    dd = (x[i] - G[g]) / sx[i]
                    lv = nlom[k] + math.log(w[c, g]) - 0.5 * dd * dd - 0.5 * r * r / v - 0.5 * math.log(v)
                    buf[kk, c, g] = lv; rbuf[kk, c, g] = r; vbuf[kk, c, g] = v
                    if lv > mx:
                        mx = lv
        s = 0.0
        for kk in range(K):
            for c in range(C):
                for g in range(g0, g1):
                    e = math.exp(buf[kk, c, g] - mx); buf[kk, c, g] = e; s += e
        ll += math.log(s) + mx
        for kk in range(K):
            for c in range(C):
                for g in range(g0, g1):
                    R = buf[kk, c, g] / s
                    if R == 0.0:
                        continue
                    r = rbuf[kk, c, g]; v = vbuf[kk, c, g]
                    gd[c, g] += R * r / v
                    gs2[c, g] += R * 0.5 * (r * r / (v * v) - 1.0 / v)
                    gw[c, g] += R / w[c, g]
    return ll


@nb.njit(nogil=True, cache=False)
def table_part(Lnodes, Vnodes, u, w, dm, sig2, a, b, j0, j1, T, dTd, dTs2, Phi):
    """T[j,l] = sum_{c,g} w[c,g] Phi((L_j - a - b u_g - dm[c,g]) / sqrt(sig2[c,g] + V_l)) for rows
    j0..j1, with its derivatives wrt dm (dTd), sig2 (dTs2) and w (Phi)."""
    C = w.shape[0]; NG = u.shape[0]; NV = Vnodes.shape[0]
    for j in range(j0, j1):
        for l in range(NV):
            t = 0.0
            for c in range(C):
                for g in range(NG):
                    v = sig2[c, g] + Vnodes[l]; s = math.sqrt(v)
                    z = (Lnodes[j] - a - b * u[g] - dm[c, g]) / s
                    P = 0.5 * math.erfc(-z / SQRT2)
                    d = INV_SQRT2PI * math.exp(-0.5 * z * z)
                    Phi[j, l, c, g] = P
                    t += w[c, g] * P
                    dTd[j, l, c, g] = -w[c, g] * d / s
                    dTs2[j, l, c, g] = -w[c, g] * d * z / (2.0 * v)
            T[j, l] = t


@nb.njit(nogil=True, cache=False)
def den_part(off, nlom, Lk, Vk, L0, hL, V0, hV, T, i0, i1, Wacc):
    """log den for galaxies i0..i1 by bilinear interpolation of T; accumulates the adjoint
    weights Wacc[j,l] += sum_i d log den_i / d T[j,l]."""
    NL, NV = T.shape
    ll = 0.0
    for i in range(i0, i1):
        den = 0.0
        for k in range(off[i], off[i + 1]):
            fj = (Lk[k] - L0) / hL; j = int(math.floor(fj))
            if j < 0:
                j = 0
            if j > NL - 2:
                j = NL - 2
            tj = fj - j
            fl = (Vk[k] - V0) / hV; l = int(math.floor(fl))
            if l < 0:
                l = 0
            if l > NV - 2:
                l = NV - 2
            tl = fl - l
            om = math.exp(nlom[k])
            den += om * ((1 - tj) * (1 - tl) * T[j, l] + tj * (1 - tl) * T[j + 1, l]
                         + (1 - tj) * tl * T[j, l + 1] + tj * tl * T[j + 1, l + 1])
        ll += math.log(den)
        for k in range(off[i], off[i + 1]):
            fj = (Lk[k] - L0) / hL; j = int(math.floor(fj))
            if j < 0:
                j = 0
            if j > NL - 2:
                j = NL - 2
            tj = fj - j
            fl = (Vk[k] - V0) / hV; l = int(math.floor(fl))
            if l < 0:
                l = 0
            if l > NV - 2:
                l = NV - 2
            tl = fl - l
            c = math.exp(nlom[k]) / den
            Wacc[j, l] += c * (1 - tj) * (1 - tl); Wacc[j + 1, l] += c * tj * (1 - tl)
            Wacc[j, l + 1] += c * (1 - tj) * tl; Wacc[j + 1, l + 1] += c * tj * tl
    return ll


class Engine:
    """Holds data and grids; evaluates the log-likelihood and its gradient with respect to the
    per-component weights w, mean offsets dm and variances sig2 on the eta grid (each C x NG)."""

    def __init__(self, x, sx, m, sm2, off, nmu, nlom, nvar, mlim, G, ncomp=2, nthreads=2, hL=0.005, nV=6):
        self.x, self.sx, self.m = x, sx, m
        self.off, self.nmu, self.nlom = off, nmu, nlom
        gal_of_node = np.repeat(np.arange(len(x)), np.diff(off))
        self.nV = sm2[gal_of_node] + nvar                 # total extra variance per node
        self.Lk = mlim - nmu
        self.G = G; self.u = G - 2.5
        self.L0 = self.Lk.min() - 2 * hL; self.hL = hL
        NL = int(math.ceil((self.Lk.max() + 2 * hL - self.L0) / hL)) + 1
        self.Lnodes = self.L0 + hL * np.arange(NL)
        vlo, vhi = self.nV.min(), self.nV.max()
        if vhi - vlo < 1e-9:
            vhi = vlo + 1e-3
        self.Vnodes = np.linspace(vlo, vhi, nV); self.V0 = vlo; self.hV = self.Vnodes[1] - self.Vnodes[0]
        self.pool = ThreadPoolExecutor(nthreads)
        n = len(x)
        # balance numerator work by node count and window width
        cw = np.cumsum(np.diff(off) * (1 + 13 * sx / sx.mean()))
        cuts = [0] + [int(np.searchsorted(cw, cw[-1] * q / nthreads)) for q in range(1, nthreads)] + [n]
        self.gcuts = list(zip(cuts[:-1], cuts[1:]))
        rc = np.linspace(0, NL, nthreads + 1).astype(int)
        self.tcuts = list(zip(rc[:-1], rc[1:]))
        NG = len(G); NVn = len(self.Vnodes); C = ncomp
        self.C = C
        self.T = np.empty((NL, NVn)); self.dTd = np.empty((NL, NVn, C, NG))
        self.dTs2 = np.empty((NL, NVn, C, NG)); self.Phi = np.empty((NL, NVn, C, NG))

    def evaluate(self, a, b, w, dm, sig2):
        """Returns ll, d/da, d/db, d/dw, d/ddm, d/dsig2 (the last three C x NG)."""
        C, NG = self.C, len(self.G)
        w = np.ascontiguousarray(w); dm = np.ascontiguousarray(dm); sig2 = np.ascontiguousarray(sig2)
        acc = [(np.zeros((C, NG)), np.zeros((C, NG)), np.zeros((C, NG))) for _ in self.gcuts]
        futs = [self.pool.submit(num_part, self.x, self.sx, self.m, self.off, self.nmu, self.nlom, self.nV,
                                 self.G, self.u, w, dm, sig2, a, b, i0, i1, *acc[t])
                for t, (i0, i1) in enumerate(self.gcuts)]
        tf = [self.pool.submit(table_part, self.Lnodes, self.Vnodes, self.u, w, dm, sig2, a, b, j0, j1,
                               self.T, self.dTd, self.dTs2, self.Phi) for (j0, j1) in self.tcuts]
        ll_num = sum(f.result() for f in futs)
        for f in tf:
            f.result()
        Ws = [np.zeros_like(self.T) for _ in self.gcuts]
        dfs = [self.pool.submit(den_part, self.off, self.nlom, self.Lk, self.nV, self.L0, self.hL, self.V0, self.hV,
                                self.T, i0, i1, Ws[t]) for t, (i0, i1) in enumerate(self.gcuts)]
        ll_den = sum(f.result() for f in dfs)
        W = sum(Ws)
        gw = sum(a_[0] for a_ in acc) - np.einsum("jl,jlcg->cg", W, self.Phi)
        gd = sum(a_[1] for a_ in acc) - np.einsum("jl,jlcg->cg", W, self.dTd)
        gs2 = sum(a_[2] for a_ in acc) - np.einsum("jl,jlcg->cg", W, self.dTs2)
        ga = gd.sum(); gb = (gd * self.u[None, :]).sum()
        return ll_num - ll_den, ga, gb, gw, gd, gs2


def hat_basis(G, knots):
    knots = np.asarray(knots, float)
    Gc = np.clip(G, knots[0], knots[-1])
    return np.stack([np.interp(Gc, knots, np.eye(len(knots))[k]) for k in range(len(knots))], 1)


def distance_nodes(cz, sigma_v):
    """Represent p(r | cz) ∝ r^2 N(cz; r, sigma_v^2) by nodes in distance modulus."""
    off = [0]; nmu = []; nlom = []; nvar = []
    t = np.linspace(-6.0, 6.0, 401)
    for c in cz:
        if sigma_v <= 0:
            nmu.append(5 * math.log10(c) + 15); nlom.append(0.0); nvar.append(0.0)
        else:
            r = c + sigma_v * t
            ok = r > 1.0
            w = np.exp(-0.5 * t[ok] ** 2) * r[ok] ** 2
            w /= w.sum()
            mu = 5 * np.log10(r[ok]) + 15
            if c < NEAR * sigma_v:
                # explicit quadrature: N_RNODES equal-probability-mass nodes of p(mu | cz)
                cdf = np.cumsum(w); cdf -= 0.5 * w
                q = (np.arange(N_RNODES) + 0.5) / N_RNODES
                nmu.extend(np.interp(q, cdf, mu)); nlom.extend([-math.log(N_RNODES)] * N_RNODES)
                nvar.extend([0.0] * N_RNODES)
            else:
                mbar = float((w * mu).sum())
                nmu.append(mbar); nlom.append(0.0); nvar.append(float((w * (mu - mbar) ** 2).sum()))
        off.append(len(nmu))
    return np.array(off, np.int64), np.array(nmu), np.array(nlom), np.array(nvar)


class TFModel:
    """Scatter of M about a + b (eta - 2.5): a zero-mean mixture of two normal components with a
    common standard deviation sigma(eta) (log sigma piecewise linear on SCAT_KNOTS; component 2 may
    get its own scale factor exp(kappa)). Component 2 has mixing fraction f(eta) (logit piecewise
    linear on FRAC_KNOTS, a free value at every knot) and sits Delta >= 0 mag fainter than component 1; the means are
    -f Delta and (1 - f) Delta, so the mean is a + b (eta - 2.5) at every eta.
    Parameters: a, b, c[ns], theta[nk], Delta, phi[nf] (, kappa)."""

    def __init__(self, gal, meta, scat_knots=SCAT_KNOTS, frac_knots=FRAC_KNOTS, n_prior_knots=N_PRIOR_KNOTS,
                 h=H_ETA, nthreads=NTHREADS, sep_scale=False, nodes=None, hL=H_TABLE_L, nV=N_TABLE_V, ftol=FTOL):
        self.x = np.ascontiguousarray(gal["logw"].to_numpy(float))
        self.sx = np.ascontiguousarray(gal["logw_err"].to_numpy(float))
        self.m = np.ascontiguousarray(gal["mag"].to_numpy(float))
        self.sm2 = np.ascontiguousarray(gal["mag_err"].to_numpy(float) ** 2)
        self.mlim = float(meta["mag_limit"])
        if nodes is None:
            nodes = distance_nodes(gal["cz"].to_numpy(float), float(meta["sigma_v"]))
        self.off, self.nmu, self.nlom, self.nvar = nodes
        lo = float(np.quantile(self.x, 0.001)) - 0.35
        hi = float(np.quantile(self.x, 0.999)) + 0.20
        ng = int(math.ceil((hi - lo) / h)) + 1
        self.G = np.linspace(lo, hi, ng); self.u = self.G - 2.5
        self.B = hat_basis(self.G, np.linspace(lo, hi, n_prior_knots))
        self.S = hat_basis(self.G, scat_knots)
        self.F = hat_basis(self.G, frac_knots) if frac_knots is not None else None
        self.ns = self.S.shape[1]; self.nk = self.B.shape[1]
        self.nf = 0 if self.F is None else self.F.shape[1]
        self.sep_scale = sep_scale
        self.eng = Engine(self.x, self.sx, self.m, self.sm2, self.off, self.nmu, self.nlom, self.nvar,
                          self.mlim, self.G, ncomp=2 if self.F is not None else 1, nthreads=nthreads,
                          hL=hL, nV=nV)
        self.ftol = ftol

    def split(self, p):
        i = 0
        a, b = p[0], p[1]; i = 2
        c = p[i:i + self.ns]; i += self.ns
        th = p[i:i + self.nk]; i += self.nk
        if self.F is None:
            return a, b, c, th, 0.0, None, 0.0
        delta = p[i]; i += 1
        phi = p[i:i + self.nf]; i += self.nf
        kappa = p[i] if self.sep_scale else 0.0
        return a, b, c, th, delta, phi, kappa

    def nll_grad(self, p):
        a, b, c, th, delta, phi, kappa = self.split(p)
        lw = self.B @ th
        lw = lw - np.logaddexp.reduce(lw)
        wg = np.exp(lw)
        sg2 = np.exp(2.0 * (self.S @ c))
        if self.F is None:
            ll, ga, gb, gw, gd, gs2 = self.eng.evaluate(a, b, wg[None, :], np.zeros((1, len(wg))), sg2[None, :])
            dwg = gw[0]; dsg2 = gs2[0]
            tail = []
        else:
            f = 1.0 / (1.0 + np.exp(-(self.F @ phi)))
            e2k = math.exp(2.0 * kappa)
            w = np.stack([wg * (1 - f), wg * f])
            dm = np.stack([-f * delta, (1 - f) * delta])
            s2 = np.stack([sg2, sg2 * e2k])
            ll, ga, gb, gw, gd, gs2 = self.eng.evaluate(a, b, w, dm, s2)
            dwg = (1 - f) * gw[0] + f * gw[1]
            df = -wg * gw[0] + wg * gw[1] - delta * (gd[0] + gd[1])
            ddelta = float((-f * gd[0] + (1 - f) * gd[1]).sum())
            dphi = self.F.T @ (df * f * (1 - f))
            dsg2 = gs2[0] + gs2[1] * e2k
            tail = [np.array([ddelta]), dphi]
            if self.sep_scale:
                tail.append(np.array([float((gs2[1] * 2.0 * sg2 * e2k).sum())]))
        dc = self.S.T @ (dsg2 * 2.0 * sg2)
        q = dwg * wg
        dth = self.B.T @ q - q.sum() * (self.B.T @ wg)
        return -ll, -np.concatenate([[ga, gb], dc, dth] + tail)

    def start(self, a0, b0, core=None):
        if core is not None:
            base = core
        else:
            mx, sd = self.x.mean(), self.x.std()
            kc = (self.B * self.G[:, None]).sum(0) / self.B.sum(0)
            th = -0.5 * ((kc - mx) / (1.5 * sd)) ** 2
            base = np.concatenate([[a0, b0], np.full(self.ns, math.log(0.4)), th])
        if self.F is None:
            return base
        extra = [np.array([0.6]), np.full(self.nf, -0.5)]
        if self.sep_scale:
            extra.append(np.array([0.0]))
        return np.concatenate([base] + extra)

    def bounds(self):
        bd = [(None, None), (None, None)] + [(math.log(0.03), math.log(3.0))] * self.ns + [(-60.0, 60.0)] * self.nk
        if self.F is not None:
            bd += [(0.0, 3.0)] + [(-8.0, 8.0)] * self.nf
            if self.sep_scale:
                bd += [(-1.5, 1.5)]
        return bd

    def fit(self, p0):
        return optimize.minimize(self.nll_grad, p0, jac=True, method="L-BFGS-B", bounds=self.bounds(),
                                 options=dict(maxiter=4000, maxcor=30, ftol=self.ftol, gtol=1e-5))


def quick_start(gal, meta):
    """Starting values: errors-in-variables-corrected regression of (mag - mu(cz)) on logw for the
    nearer half of the sample (less truncated)."""
    mu = 5 * np.log10(gal["cz"].to_numpy(float)) + 15
    y = gal["mag"].to_numpy(float) - mu
    x = gal["logw"].to_numpy(float) - 2.5
    near = gal["cz"].to_numpy(float) <= np.median(gal["cz"].to_numpy(float))
    C = np.cov(x[near], y[near])
    b = C[0, 1] / max(C[0, 0] - np.mean(gal["logw_err"].to_numpy(float)[near] ** 2), 1e-4)
    b = float(np.clip(b, -12.0, -3.0))
    a = float(np.mean(y[near]) - b * np.mean(x[near]))
    return a, b


def mixture_starts(model, a0, b0, core):
    """Two deterministic starts for the mixture. The one-component solution (Delta = 0) is a
    stationary point of the likelihood, so both start at Delta = 0.8: one with an equal split, one
    with the fraction of the faint component rising with line width."""
    k = 2 + model.ns + model.nk
    starts = []
    for phi in (np.zeros(model.nf), np.linspace(-2.0, 2.0, model.nf)):
        p0 = model.start(a0, b0, core=core)
        p0[k] = 0.8
        p0[k + 1:k + 1 + model.nf] = phi
        starts.append(p0)
    return starts


QUANTILE_ETAS = (2.35, 2.55, 2.75)
QUANTILE_PROBS = (0.10, 0.90)


def mixture_quantile(p, weights, means, sds):
    """Quantile of a normal mixture by bisection on its CDF."""
    lo, hi = -20.0, 20.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        cdf = sum(w * 0.5 * math.erfc(-(mid - m) / (s * SQRT2)) for w, m, s in zip(weights, means, sds))
        if cdf < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def scatter_quantiles(model, p):
    """10th and 90th percentiles of eps = M - (a + b (eta - 2.5)) at each eta in QUANTILE_ETAS,
    from the fitted zero-mean mixture."""
    a, b, c, th, delta, phi, kappa = model.split(p)
    out = []
    for e in QUANTILE_ETAS:
        sig = math.exp(float(np.interp(e, model.G, model.S @ c)))
        f = 1.0 / (1.0 + math.exp(-float(np.interp(e, model.G, model.F @ phi))))
        w, mu, sd = (1.0 - f, f), (-f * delta, (1.0 - f) * delta), (sig, sig * math.exp(kappa))
        out.append([mixture_quantile(q, w, mu, sd) for q in QUANTILE_PROBS])
    return out


def estimate(data_dir):
    gal = pd.read_csv(os.path.join(data_dir, "galaxies.csv"))
    with open(os.path.join(data_dir, "survey.json")) as fh:
        meta = json.load(fh)
    a0, b0 = quick_start(gal, meta)
    # stage 1: single normal component (fixed-shape scatter) for starting values
    one = TFModel(gal, meta, frac_knots=None)
    p1 = one.fit(one.start(a0, b0)).x
    # stage 2: zero-mean two-component scatter with a width-dependent mixing fraction
    model = TFModel(gal, meta, nodes=(one.off, one.nmu, one.nlom, one.nvar))
    best = None
    for p0 in mixture_starts(model, a0, b0, p1):
        r = model.fit(p0)
        if best is None or r.fun < best.fun:
            best = r
    return {"zero_point": float(best.x[0]), "slope": float(best.x[1]),
            "scatter_quantiles": scatter_quantiles(model, best.x)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    res = estimate(args.data_dir)
    with open(args.output, "w") as fh:
        json.dump(res, fh)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Tully-Fisher (direct relation) calibration from a flux-limited redshift survey.

Method: full forward-model maximum (penalised) likelihood of the observed catalogue (cz, mag, logw)
conditional on the selection (mag <= mag_limit, cz_min <= cz <= cz_max):

  * true distances r from the uniform-density prior (dN ~ r^2 dr), cz = r + N(0, sigma_v);
  * a non-parametric line-width function (cubic-spline log-density on an eta grid);
  * M | eta = a + b (eta - 2.5) + eps with E[eps | eta] = 0 enforced exactly at every eta.
    Default ('conv') structure: eps = sigma(eta) Z + Delta, Z ~ N(0,1), log sigma quadratic in eta,
    Delta an eta-independent non-parametric distribution (Gaussian-kernel mixture on a fixed grid,
    smoothness-penalised spline log-weights).  Alternative ('scale'): eps = t(eta) * Z' with Z'
    non-parametric; used only if it fits decisively better;
  * Gaussian measurement errors on mag and logw with the stated per-galaxy sigmas (logw deconvolved
    through the eta grid, mag error and distance-modulus uncertainty convolved analytically).

L_i = sum_j phi_j A_ij T_ij / sum_j phi_j S_j(sigma_m,i), with A_ij the line-width likelihood,
T_ij the (cz, mag) likelihood at eta_j integrated over distance and scatter, S_j the
selection-weighted volume.  Analytic gradients (numba), L-BFGS-B then Hessian-whitened L-BFGS.
"""
import argparse
import json
import math
import os
import time

os.environ.setdefault('NUMBA_NUM_THREADS', '2')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.special import ndtr, log_ndtr  # noqa: E402
from scipy.interpolate import BSpline  # noqa: E402
import numba as nb  # noqa: E402

T_START = time.time()
TIME_BUDGET = 500.0   # seconds of wall time after which optimisation stops (limit is 600 s)


class TimeUp(Exception):
    pass


# ----------------------------------------------------------------------------
# numba kernels
# ----------------------------------------------------------------------------
@nb.njit(parallel=True, fastmath=False, cache=False)
def gal_kernel(nchunk, eta, heta, pi, c0, dl, v, omega, m, sm2, w, sw, jlo, jhi,
               qstart, qn, qmu, qtau2, qp):
    """Per-galaxy numerators and gradient accumulators.

    Scatter density components k=0..K-1 have centres c0_j + k*dl_j (in M) and variance v_j.
    T_ij = sum_q p_iq sum_k pi_k N(m_i - mu_iq; c0_j + k dl_j, v_j + sm2_i + tau2_iq)
    Returns lognum_i and accumulators
      g_om[j]  = sum_i A_ij T_ij / num_i
      g_c0[j]  = sum_i omega_j A_ij sum_k pi_k dT/dc_jk / num_i
      g_ck[j]  = same with weight k
      g_v[j]   = sum_i omega_j A_ij sum_k pi_k dT/dv_j / num_i
      g_pi[k]  = sum_i sum_j omega_j A_ij T_ijk / num_i
    """
    N = m.shape[0]
    nj = c0.shape[0]
    K = pi.shape[1]
    lognum = np.zeros(N)
    g_om = np.zeros((nchunk, nj))
    g_c0 = np.zeros((nchunk, nj))
    g_ck = np.zeros((nchunk, nj))
    g_v = np.zeros((nchunk, nj))
    g_pi = np.zeros((nchunk, nj, K))
    csize = (N + nchunk - 1) // nchunk
    for ch in nb.prange(nchunk):
        i0 = ch * csize
        i1 = min(N, i0 + csize)
        maxj = 1
        for i in range(i0, i1):
            if jhi[i] - jlo[i] > maxj:
                maxj = jhi[i] - jlo[i]
        T = np.zeros(maxj)
        T0 = np.zeros(maxj)
        T1 = np.zeros(maxj)
        TV = np.zeros(maxj)
        TK = np.zeros((maxj, K))
        A = np.zeros(maxj)
        Nk = np.zeros(K)
        for i in range(i0, i1):
            num = 0.0
            nloc = jhi[i] - jlo[i]
            for jj in range(nloc):
                j = jlo[i] + jj
                # line-width likelihood integrated over the eta cell (valid for any logw_err)
                zp_ = (eta[j] + 0.5 * heta - w[i]) / sw[i]
                zm_ = (eta[j] - 0.5 * heta - w[i]) / sw[i]
                A[jj] = 0.5 * (math.erf(zp_ * 0.7071067811865476) - math.erf(zm_ * 0.7071067811865476)) / heta
                t = 0.0
                t0 = 0.0
                t1 = 0.0
                tv = 0.0
                for k in range(K):
                    TK[jj, k] = 0.0
                d_ = dl[j]
                for q in range(qstart[i], qstart[i] + qn[i]):
                    V = v[j] + sm2[i] + qtau2[q]
                    iV = 1.0 / V
                    d = m[i] - qmu[q] - c0[j]          # e_k = d - k*d_
                    pref = qp[q] / math.sqrt(V)
                    half = 6.5 * math.sqrt(V) / d_
                    kc = d / d_
                    klo = int(math.floor(kc - half))
                    khi = int(math.ceil(kc + half))
                    if klo < 0:
                        klo = 0
                    if khi > K - 1:
                        khi = K - 1
                    if klo > khi:
                        continue
                    # Gaussian values on the equally spaced centres by recurrence
                    e = d - klo * d_
                    g = pref * math.exp(-0.5 * e * e * iV)
                    Qf = math.exp(-d_ * d_ * iV)
                    R = math.exp((e * d_ - 0.5 * d_ * d_) * iV)
                    for k in range(klo, khi + 1):
                        if k > klo:
                            g = g * R
                            R = R * Qf
                        if pi[j, k] < 1e-12:
                            continue
                        e = d - k * d_
                        gp = g * pi[j, k]
                        ev = e * iV
                        t += gp
                        t0 += gp * ev
                        t1 += gp * ev * k
                        tv += gp * 0.5 * (ev * ev - iV)
                        TK[jj, k] += g
                T[jj] = t
                T0[jj] = t0
                T1[jj] = t1
                TV[jj] = tv
                num += omega[j] * A[jj] * t
            if num < 1e-300:
                num = 1e-300
            lognum[i] = math.log(num)
            inv = 1.0 / num
            for jj in range(nloc):
                j = jlo[i] + jj
                wa = A[jj] * inv
                ow = omega[j] * wa
                g_om[ch, j] += wa * T[jj]
                g_c0[ch, j] += ow * T0[jj]
                g_ck[ch, j] += ow * T1[jj]
                g_v[ch, j] += ow * TV[jj]
                for k in range(K):
                    g_pi[ch, j, k] += ow * TK[jj, k]
    return lognum, g_om, g_c0, g_ck, g_v, g_pi


@nb.njit(parallel=True, fastmath=False, cache=False)
def sel_kernel(mlim, pi, c0, dl, v, sig2, mug, Wg, cumW, ghz, ghw):
    """S_jkn = int dmu W(mu) Phi((mlim - c_jk - mu)/sd) = E_Z[CW(mlim - c_jk - sd Z)],  sd^2 = v_j + sig2_n,
    with CW the piecewise-linear cumulative of W on the mu grid and Gauss-Hermite nodes ghz (probabilists').
    Derivatives are exact for this approximation."""
    nj = c0.shape[0]
    K = pi.shape[1]
    ns = sig2.shape[0]
    G = mug.shape[0]
    nq = ghz.shape[0]
    mu0 = mug[0]
    dmu = mug[1] - mug[0]
    S = np.zeros((nj, K, ns))
    SC0 = np.zeros((nj, ns))
    SCk = np.zeros((nj, ns))
    SV = np.zeros((nj, ns))
    for j in nb.prange(nj):
        for n in range(ns):
            VV = v[j] + sig2[n]
            sd = math.sqrt(VV)
            for k in range(K):
                if pi[j, k] < 1e-12:
                    continue
                mc = mlim - c0[j] - k * dl[j]
                s = 0.0
                dmc = 0.0
                dsd = 0.0
                for q in range(nq):
                    y = mc - sd * ghz[q]
                    # cumW[g] = sum_{g'<g} Wg ; Wg sits on the bin [mug[g]-dmu/2, mug[g]+dmu/2]
                    tpos = (y - mu0) / dmu + 0.5
                    if tpos <= 0.0:
                        cw = 0.0
                        wd = 0.0
                    elif tpos >= G:
                        cw = cumW[G]
                        wd = 0.0
                    else:
                        g = int(tpos)
                        fr = tpos - g
                        cw = cumW[g] + fr * Wg[g]
                        wd = Wg[g] / dmu
                    s += ghw[q] * cw
                    dmc += ghw[q] * wd
                    dsd += -ghw[q] * wd * ghz[q]
                S[j, k, n] = s
                # c_jk enters through mc = mlim - c_jk ; v through sd
                dc = -dmc
                SC0[j, n] += pi[j, k] * dc
                SCk[j, n] += pi[j, k] * dc * k
                SV[j, n] += pi[j, k] * dsd / (2.0 * sd)
    return S, SC0, SCk, SV


@nb.njit(parallel=True, cache=False)
def gmm_fit(X, P, K, niter):
    """weighted 1-D Gaussian mixture fit (EM) for each row of grid X with weights P."""
    N, G = X.shape
    MU = np.zeros((N, K))
    VA = np.zeros((N, K))
    WW = np.zeros((N, K))
    for i in nb.prange(N):
        x = X[i]
        p = P[i]
        cdf = np.cumsum(p)
        mu = np.zeros(K)
        va = np.zeros(K)
        ww = np.ones(K) / K
        m0 = 0.0
        for g in range(G):
            m0 += p[g] * x[g]
        v0 = 0.0
        for g in range(G):
            v0 += p[g] * (x[g] - m0) ** 2
        for k in range(K):
            qk = (k + 0.5) / K
            idx = np.searchsorted(cdf, qk)
            mu[k] = x[min(idx, G - 1)]
            va[k] = v0 / K
        R = np.zeros((G, K))
        for it in range(niter):
            for g in range(G):
                tot = 0.0
                for k in range(K):
                    e = x[g] - mu[k]
                    R[g, k] = ww[k] * math.exp(-0.5 * e * e / va[k]) / math.sqrt(va[k])
                    tot += R[g, k]
                if tot > 0:
                    for k in range(K):
                        R[g, k] = R[g, k] / tot * p[g]
            for k in range(K):
                sw_ = 0.0
                sx = 0.0
                for g in range(G):
                    sw_ += R[g, k]
                    sx += R[g, k] * x[g]
                if sw_ < 1e-12:
                    continue
                mu[k] = sx / sw_
                sv = 0.0
                for g in range(G):
                    sv += R[g, k] * (x[g] - mu[k]) ** 2
                va[k] = max(sv / sw_, 1e-6)
                ww[k] = sw_
            tw = ww.sum()
            for k in range(K):
                ww[k] /= tw
        MU[i] = mu
        VA[i] = va
        WW[i] = ww
    return MU, VA, WW


FAMILY_NPAR = {'gauss': 1, 'exg': 3, '2g': 4, 'exg2': 4}
FAMILY_INIT = {'gauss': [np.log(0.3)], 'exg': [np.log(0.3), -2.0, np.log(0.8)],
               '2g': [np.log(0.3), -2.0, 1.0, np.log(0.8)], 'exg2': [np.log(0.3), -2.0, np.log(0.8), -3.0]}


def family_logdens(fam, th, z, h):
    """log density (up to a constant) of the standardised scatter on grid z; the grid kernel adds
    variance h^2, so core widths are 'excess' widths (sigma' with sigma^2 = sigma'^2 + h^2)."""
    if fam == 'gauss':
        sc = np.exp(th[0])
        return -0.5 * (z / sc) ** 2
    if fam == '2g':
        sc = np.exp(th[0]); f = 1 / (1 + np.exp(-th[1])); d = th[2]; s2 = np.exp(th[3])
        l1 = np.log(1 - f) - np.log(sc) - 0.5 * (z / sc) ** 2
        l2 = np.log(f) - np.log(s2) - 0.5 * ((z - d) / s2) ** 2
        return np.logaddexp(l1, l2)
    if fam in ('exg', 'exg2'):
        sc = np.exp(th[0]); f = 1 / (1 + np.exp(-th[1])); tau = np.exp(th[2])
        l1 = np.log(1 - f) - np.log(sc) - 0.5 * (z / sc) ** 2 - 0.5 * np.log(2 * np.pi)
        l2 = np.log(f) - np.log(tau) + sc ** 2 / (2 * tau ** 2) - z / tau + log_ndtr(z / sc - sc / tau)
        out = np.logaddexp(l1, l2)
        if fam == 'exg2':   # additional bright-side exponential tail with the same weight scale
            tb = np.exp(th[3]) * tau
            l3 = np.log(f) + np.log(0.25) - np.log(tb) + sc ** 2 / (2 * tb ** 2) + z / tb + log_ndtr(-z / sc - sc / tb)
            out = np.logaddexp(out, l3)
        return out
    raise ValueError(fam)


def bspline_basis(xv, lo, hi, dx, k=3):
    """cubic B-spline design matrix on [lo, hi] with knot spacing ~dx."""
    nint = max(int(np.ceil((hi - lo) / dx)), 1)
    inner = np.linspace(lo, hi, nint + 1)
    h = inner[1] - inner[0]
    t = np.r_[lo - h * np.arange(k, 0, -1), inner, hi + h * np.arange(1, k + 1)]
    xx = np.clip(xv, lo, hi)
    Bm = BSpline.design_matrix(xx, t, k).toarray()
    return Bm


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
class Model:
    def __init__(self, df, meta, h_eta=0.015, knot_dx=0.05, ncomp_near=3, tau_far=0.10,
                 nchunk=8, nsig_w=4.5, zlo=-2.5, zhi=3.5, dz=0.12, hz=0.12,
                 zknot=0.4, lam_gamma=1.0, lam_beta=1.0, shape_slope=False, family='spline',
                 zcore=0.0, g0_init=-6.0, lam_ridge=0.02):
        cz = df['cz'].to_numpy(float)
        m = df['mag'].to_numpy(float)
        sm = np.maximum(np.abs(df['mag_err'].to_numpy(float)), 1e-4)
        w = df['logw'].to_numpy(float)
        sw = np.maximum(np.abs(df['logw_err'].to_numpy(float)), 1e-4)
        self.mlim = float(meta['mag_limit'])
        self.czmin = float(meta['cz_min'])
        self.czmax = float(meta['cz_max'])
        self.sv = float(meta['sigma_v'])
        self.N = len(cz)
        self.nchunk = nchunk
        self.lam_gamma = lam_gamma
        self.lam_beta = lam_beta
        # scatter grid (standardised units = mag at eta = 2.5)
        self.zk = np.arange(zlo, zhi + 1e-9, dz)
        self.K = len(self.zk)
        self.dz = dz
        self.hz = hz
        self.Bz = bspline_basis(self.zk, zlo, zhi, zknot)
        self.nc = self.Bz.shape[1]
        self.shape_slope = bool(shape_slope)
        self.family = family
        self.g0_init = g0_init
        self.lam_ridge = lam_ridge
        self.zcore = zcore
        if family == 'spline':
            self.nsh = self.nc * (2 if self.shape_slope else 1)
        else:
            self.shape_slope = False
            self.nsh = FAMILY_NPAR[family]
        # eta grid
        lo = np.min(w - nsig_w * sw) - 0.03
        hi = np.max(w + nsig_w * sw) + 0.03
        self.eta = np.arange(lo, hi + h_eta, h_eta)
        self.heta = float(h_eta)
        self.x = self.eta - 2.5
        nj = len(self.eta)
        self.jlo = np.searchsorted(self.eta, w - nsig_w * sw - 0.5 * h_eta).astype(np.int64)
        self.jhi = np.searchsorted(self.eta, w + nsig_w * sw + 0.5 * h_eta).astype(np.int64)
        self.jhi = np.minimum(np.maximum(self.jhi, self.jlo + 1), nj)
        self.m, self.sm2, self.w, self.sw = m, sm ** 2, w, sw
        # cubic B-spline basis for log psi(eta)
        self.B = bspline_basis(self.eta, lo, hi, knot_dx)
        self.nk = self.B.shape[1]
        self.knots_c = np.linspace(lo, hi, self.nk)   # approximate coefficient locations
        self._setup_mu_quadrature(cz, ncomp_near, tau_far)
        # selection integral grid in mu
        rmax = self.czmax + 8.0 * self.sv
        mu_hi = 5 * np.log10(rmax) + 15
        mu_lo = 5 * np.log10(rmax * 1e-3) + 15
        dmu = 0.04
        mug = np.arange(mu_lo, mu_hi + dmu, dmu)
        r = 10 ** ((mug - 15) / 5)
        pcz = ndtr((self.czmax - r) / self.sv) - ndtr((self.czmin - r) / self.sv)
        W = r ** 3 * pcz
        W = W / W.sum()
        keep = W > 1e-15
        self.mug = mug[keep]
        self.Wg = W[keep]
        self.cumW = np.r_[0.0, np.cumsum(self.Wg)]
        gz, gw = np.polynomial.hermite_e.hermegauss(24)
        self.ghz = gz.astype(float)
        self.ghw = (gw / gw.sum()).astype(float)
        # sigma_m nodes for the selection normalisation
        smin, smax = sm.min(), sm.max()
        if smax - smin < 1e-6:
            snodes = np.array([smin, smin + 1e-6])
        else:
            snodes = np.linspace(smin, smax, 3)
        self.sig2 = snodes ** 2
        pos = np.interp(sm, snodes, np.arange(len(snodes)))
        i0 = np.clip(np.floor(pos).astype(int), 0, len(snodes) - 2)
        f = pos - i0
        lam = np.zeros((self.N, len(snodes)))
        lam[np.arange(self.N), i0] = 1 - f
        lam[np.arange(self.N), i0 + 1] = f
        self.lam = lam
        self.S0 = np.ones(nj)
        self.best = (np.inf, None)
        self.history = None

    def _setup_mu_quadrature(self, cz, ncomp_near, tau_far):
        """p(mu | cz) ~ r^3 N(cz; r, sigma_v): moment-matched Gaussian (far) or GMM (near)."""
        sv = self.sv
        N = len(cz)
        G = 400
        rhi = np.maximum(cz + 8 * sv, 10.0)
        rlo = np.maximum(cz - 8 * sv, 1e-3 * rhi)
        mlo = 5 * np.log10(rlo) + 15
        mhi = 5 * np.log10(rhi) + 15
        t = np.linspace(0, 1, G)
        mg = mlo[:, None] + (mhi - mlo)[:, None] * t[None, :]
        r = 10 ** ((mg - 15) / 5)
        lp = 3 * np.log(r) - 0.5 * ((cz[:, None] - r) / sv) ** 2
        p = np.exp(lp - lp.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        mean = (p * mg).sum(1)
        var = (p * (mg - mean[:, None]) ** 2).sum(1)
        far = np.sqrt(var) < tau_far
        qmu = np.zeros((N, ncomp_near))
        qt = np.zeros((N, ncomp_near))
        qp = np.zeros((N, ncomp_near))
        qmu[far, 0] = mean[far]
        qt[far, 0] = var[far]
        qp[far, 0] = 1.0
        near = np.where(~far)[0]
        if len(near):
            mu_c, var_c, w_c = gmm_fit(mg[near], p[near], ncomp_near, 150)
            qmu[near] = mu_c
            qt[near] = var_c
            qp[near] = w_c
        qn = np.where(far, 1, ncomp_near)
        self.qstart = np.r_[0, np.cumsum(qn)[:-1]].astype(np.int64)
        self.qn = qn.astype(np.int64)
        self.qmu = np.concatenate([qmu[i, :qn[i]] for i in range(N)])
        self.qtau2 = np.concatenate([qt[i, :qn[i]] for i in range(N)])
        self.qp = np.concatenate([qp[i, :qn[i]] for i in range(N)])

    # parameter vector: [a, b, l1, l2, g0, g1, g2, cgam(nsh), beta(nk)]
    #   component positions  c_jk = a + b x_j + t_j (z_k - zbar_j),  t_j = exp(l1 x + l2 x^2)
    #   component variances  v_j  = (t_j h)^2 + exp(2 (g0 + g1 x + g2 x^2))
    #   log pi_jk = Bz @ cgam (+ x_j Bz @ dgam if shape_slope)
    NG = 7

    def unpack(self, p):
        o = self.NG
        nc = self.nc
        if self.family != 'spline':
            cg, dg = p[o:o + self.nsh], None
        else:
            cg = p[o:o + nc]
            dg = p[o + nc:o + 2 * nc] if self.shape_slope else None
        return p[0], p[1], p[2:4], p[4:7], cg, dg, p[o + self.nsh:]

    def gamma0(self, cg):
        if self.family == 'spline':
            return self.Bz @ cg
        return family_logdens(self.family, cg, self.zk - self.zcore, self.hz)

    def scatter(self, cg, dg):
        U = np.tile(self.gamma0(cg), (len(self.x), 1))
        if dg is not None:
            U = U + self.x[:, None] * (self.Bz @ dg)[None, :]
        pi = np.exp(U - U.max(1, keepdims=True))
        pi /= pi.sum(1, keepdims=True)
        zbar = pi @ self.zk
        return pi, zbar

    def primitives(self, p):
        a, b, l, g, cg, dg, beta = self.unpack(p)
        x = self.x
        pi, zbar = self.scatter(cg, dg)
        t = np.exp(l[0] * x + l[1] * x * x)
        sx2 = np.exp(2.0 * (g[0] + g[1] * x + g[2] * x * x))
        c0 = a + b * x + t * (self.zk[0] - zbar)
        dl = t * self.dz
        v = (t * self.hz) ** 2 + sx2
        return pi, zbar, t, c0, dl, v, sx2

    def penalty(self, p):
        nc = self.nc
        o = self.NG
        gpen = np.zeros_like(p)
        pen = 0.0
        blocks = [(o, nc, self.lam_gamma)] if self.family == 'spline' else []
        if self.shape_slope:
            blocks.append((o + nc, nc, self.lam_gamma))
        blocks.append((o + self.nsh, self.nk, self.lam_beta))
        for off, n, lam in blocks:
            c = p[off:off + n]
            d2 = c[2:] - 2 * c[1:-1] + c[:-2]
            pen += lam * np.sum(d2 ** 2)
            gg = np.zeros(n)
            gg[2:] += 2 * lam * d2
            gg[1:-1] += -4 * lam * d2
            gg[:-2] += 2 * lam * d2
            mc = c.mean()
            pen += 1e-2 * mc ** 2
            gg += 2e-2 * mc / n
            gpen[off:off + n] = gg
        # weak ridge on the eta-dependence of the scale functions (removes flat drifts when the
        # extra Gaussian core width is negligible)
        for i in (2, 3, 5, 6):
            pen += self.lam_ridge * p[i] ** 2
            gpen[i] += 2 * self.lam_ridge * p[i]
        # soft floor on g0 (extra core width >= ~e^-6 * ... ) to avoid drifting to -infinity
        if p[4] < -6.0 and p[4] > -29.0:
            pen += 0.5 * (p[4] + 6.0) ** 2
            gpen[4] += (p[4] + 6.0)
        return pen, gpen

    def negll(self, p):
        if time.time() - T_START > TIME_BUDGET:
            raise TimeUp()
        o = self.NG
        x = self.x
        pi, zbar, t, c0, dl, v, sx2 = self.primitives(p)
        beta = p[o + self.nsh:]
        bf = self.B @ beta
        omega = np.exp(bf - bf.max()) / self.S0
        lognum, g_om, g_c0, g_ck, g_v, g_pi = gal_kernel(
            self.nchunk, self.eta, self.heta, pi, c0, dl, v, omega, self.m, self.sm2, self.w, self.sw,
            self.jlo, self.jhi, self.qstart, self.qn, self.qmu, self.qtau2, self.qp)
        g_om = g_om.sum(0)
        g_c0 = g_c0.sum(0)
        g_ck = g_ck.sum(0)
        g_v = g_v.sum(0)
        g_pi = g_pi.sum(0)
        S, SC0, SCk, SV = sel_kernel(self.mlim, pi, c0, dl, v, self.sig2, self.mug, self.Wg, self.cumW, self.ghz, self.ghw)
        Sjn = np.einsum('jk,jkn->jn', pi, S)
        D = omega @ Sjn
        den = self.lam @ D
        ll = lognum.sum() - np.log(den).sum()
        Lam = self.lam.T @ (1.0 / den)
        d_om = g_om - Sjn @ Lam
        C0 = g_c0 - omega * (SC0 @ Lam)        # sum_k dll/dc_jk
        Ck = g_ck - omega * (SCk @ Lam)        # sum_k k dll/dc_jk
        Vg = g_v - omega * (SV @ Lam)          # dll/dv_j
        P = g_pi - omega[:, None] * np.einsum('jkn,n->jk', S, Lam)   # dll/dpi_jk
        grad = np.zeros_like(p)
        grad[0] = C0.sum()
        grad[1] = (x * C0).sum()
        # position scale t: c_jk = a + b x + t (z_k - zbar), z_k = z_0 + k dz ; v has (t h)^2
        sc = t * ((self.zk[0] - zbar) * C0 + self.dz * Ck) + 2.0 * (t * self.hz) ** 2 * Vg
        grad[2] = (x * sc).sum()
        grad[3] = (x * x * sc).sum()
        sg = 2.0 * sx2 * Vg
        grad[4] = sg.sum()
        grad[5] = (x * sg).sum()
        grad[6] = (x * x * sg).sum()
        dzbar = -(t * C0)                          # dll/dzbar_j
        Pt = P + dzbar[:, None] * self.zk[None, :]
        G = pi * (Pt - (pi * Pt).sum(1, keepdims=True))
        if self.family == 'spline':
            grad[o:o + self.nc] = self.Bz.T @ G.sum(0)
        else:
            Gk = G.sum(0)
            th = p[o:o + self.nsh]
            for k in range(self.nsh):
                e_ = 1e-6
                t1 = th.copy(); t1[k] += e_
                t2 = th.copy(); t2[k] -= e_
                grad[o + k] = np.dot(Gk, self.gamma0(t1) - self.gamma0(t2)) / (2 * e_)
        if self.shape_slope:
            grad[o + self.nc:o + 2 * self.nc] = self.Bz.T @ (x @ G)
        grad[o + self.nsh:] = self.B.T @ (omega * d_om)
        pen, gpen = self.penalty(p)
        f = -ll + pen
        g = -grad + gpen
        if f < self.best[0]:
            self.best = (f, p.copy())
        if self.history is not None:
            self.history.append((time.time() - T_START, f, p[0], p[1]))
        return f, g

    def set_S0(self, p):
        pi, zbar, t, c0, dl, v, sx2 = self.primitives(p)
        S, _, _, _ = sel_kernel(self.mlim, pi, c0, dl, v, self.sig2, self.mug, self.Wg, self.cumW, self.ghz, self.ghw)
        Sjn = np.einsum('jk,jkn->jn', pi, S)
        self.S0 = np.maximum(Sjn.mean(1), 1e-300)

    def initial_params(self, df, sig0=0.35):
        w = df['logw'].to_numpy(float)
        cz = df['cz'].to_numpy(float)
        M = df['mag'].to_numpy(float) - (5 * np.log10(np.maximum(cz, 100.0)) + 15)
        X = np.vstack([np.ones_like(M), M + 21]).T
        cc = np.linalg.lstsq(X, w - 2.5, rcond=None)[0]
        b0 = 1.0 / cc[1] if cc[1] < -0.02 else -7.5
        b0 = float(np.clip(b0, -12, -3))
        a0 = float(np.median(M - b0 * (w - 2.5)))
        vv = max(sig0 ** 2 - self.hz ** 2, 0.01)
        gamma = -0.5 * self.zk ** 2 / vv
        cg = np.linalg.lstsq(self.Bz, gamma, rcond=None)[0]
        cg -= cg.mean()
        bins = np.linspace(self.eta[0], self.eta[-1], 60)
        hist = np.histogram(w, bins=bins)[0] + 0.5
        cen = 0.5 * (bins[1:] + bins[:-1])
        target = np.interp(self.eta, cen, np.log(hist / hist.sum()))
        beta = np.linalg.lstsq(self.B, target, rcond=None)[0]
        beta -= beta.mean()
        gamma = np.r_[cg, np.zeros(self.nc)] if self.shape_slope else cg
        if self.family != 'spline':
            gamma = np.array(FAMILY_INIT[self.family], float)
        return np.concatenate([[a0, b0, 0.0, 0.0, self.g0_init, 0.0, 0.0], gamma, beta])


# ----------------------------------------------------------------------------
# optimisation
# ----------------------------------------------------------------------------
def diag_hessian(fun, p, step=1e-4):
    f0, g0 = fun(p)
    H = np.zeros(len(p))
    for i in range(len(p)):
        q = p.copy()
        q[i] += step
        H[i] = (fun(q)[1][i] - g0[i]) / step
    return H


def run_scaled(fun, p0, bounds, D, maxiter, ftol, gtol):
    lo = np.array([(-np.inf if b[0] is None else b[0]) for b in bounds])
    hi = np.array([(np.inf if b[1] is None else b[1]) for b in bounds])
    zb = [(None if not np.isfinite(l_) else l_, None if not np.isfinite(h_) else h_)
          for l_, h_ in zip((lo - p0) / D, (hi - p0) / D)]

    def f(z):
        v, g = fun(p0 + D * z)
        return v, g * D
    res = minimize(f, np.zeros_like(p0), jac=True, method='L-BFGS-B', bounds=zb,
                   options=dict(maxiter=maxiter, maxfun=maxiter * 2, ftol=ftol, gtol=gtol, maxcor=30))
    return p0 + D * res.x, res


def full_hessian(fun, p, step=1e-4):
    f0, g0 = fun(p)
    n = len(p)
    H = np.zeros((n, n))
    for i in range(n):
        q = p.copy()
        q[i] += step
        H[i] = (fun(q)[1] - g0) / step
    return 0.5 * (H + H.T)


def run_whitened(fun, p0, H, maxiter, ftol, gtol):
    lam, V = np.linalg.eigh(H)
    lam = np.abs(lam)
    lam = np.maximum(lam, 1e-8 * lam.max())
    L = V / np.sqrt(lam)[None, :]

    def f(z):
        v, g = fun(p0 + L @ z)
        return v, L.T @ g
    res = minimize(f, np.zeros_like(p0), jac=True, method='L-BFGS-B',
                   options=dict(maxiter=maxiter, maxfun=maxiter * 2, ftol=ftol, gtol=gtol, maxcor=30))
    return p0 + L @ res.x, res


def fit(df, meta, structure='conv', verbose=False, maxiter1=110, maxiter2=200, p0=None, write_cb=None,
        history=None, model=None, **kw):
    """structure: 'scale' (shape scaled by t(eta)), 'conv' (fixed-position distortion convolved with a
    Gaussian core of width sigma(eta)), or 'general' (both t(eta) and sigma(eta) free)."""
    if structure == 'scale':
        kw.setdefault('g0_init', -30.0)
    else:
        kw.setdefault('g0_init', np.log(0.25))
    if model is None:
        model = Model(df, meta, **kw)
        model.history = history
        if p0 is None:
            sig0 = 0.35 if structure == 'scale' else 0.25
            p0 = model.initial_params(df, sig0=sig0)
        model.set_S0(p0)
    n = len(p0)
    fixed = []
    if structure == 'scale':
        fixed = [4, 5, 6]
    elif structure == 'conv':
        fixed = [2, 3]
    else:
        fixed = []
    free = np.array([i for i in range(n) if i not in fixed])
    template = p0.copy()

    def fun(q):
        p = template.copy()
        p[free] = q
        f, g = model.negll(p)
        return f, g[free]

    bounds_all = [(None, None), (None, None), (-5, 5), (-30, 30), (-30, 2), (-12, 12), (-40, 40)]
    bounds_all += [(-80, 80)] * model.nsh + [(-80, 80)] * model.nk
    bounds = [bounds_all[i] for i in free]
    t0 = time.time()
    q = p0[free].copy()
    info = {'structure': structure}
    H = None
    try:
        if maxiter1 > 0:
            Hd = diag_hessian(fun, q)
            D = 1.0 / np.sqrt(np.maximum(np.abs(Hd), 1e-3 * np.median(np.abs(Hd))))
            q, res = run_scaled(fun, q, bounds, D, maxiter1, 1e-10, 1e-5)
            info['nit1'] = res.nit
        else:
            res = type('R', (), dict(nit=0, fun=fun(q)[0]))
        if verbose:
            print('stage1 %.1fs nit %d f=%.4f a=%.4f b=%.4f' % (time.time() - t0, res.nit, res.fun, q[0], q[1]),
                  flush=True)
        if write_cb is not None:
            write_cb(q)
        for it in range(2):
            H = full_hessian(fun, q)
            q, res = run_whitened(fun, q, H, maxiter2, 1e-13, 1e-6)
            info['nit2_%d' % it] = res.nit
            if verbose:
                print('stage2.%d %.1fs nit %d f=%.4f a=%.4f b=%.4f' % (it, time.time() - t0, res.nit, res.fun,
                                                                       q[0], q[1]), flush=True)
            if write_cb is not None:
                write_cb(q)
            if res.nit < 60:
                break
    except TimeUp:
        info['timeup'] = True
        if model.best[1] is not None:
            q = model.best[1][free]
        if verbose:
            print('time budget reached; using best parameters so far', flush=True)
    p = template.copy()
    p[free] = q
    info['fun'] = model.best[0]
    info['H'] = H
    info['free'] = free
    info['p'] = p
    return p, model, info


def fit_auto(df, meta, verbose=False, write_cb=None, history=None, **kw):
    """Fit the 'conv' structure, then release the position scale t(eta) ('general') starting from it."""
    p1, m1, info1 = fit(df, meta, structure='conv', verbose=verbose, write_cb=write_cb, history=history, **kw)
    if info1.get('timeup'):
        return p1, m1, info1
    if write_cb is not None:
        write_cb(p1)
    p2, m2, info2 = fit(df, meta, structure='general', verbose=verbose, write_cb=write_cb, history=history,
                        p0=p1.copy(), maxiter1=0, model=m1)
    if not np.isfinite(info2['fun']) or info2['fun'] > info1['fun']:
        return p1, m1, info1
    info2['conv'] = (float(p1[0]), float(p1[1]), float(info1['fun']))
    return p2, m2, info2


def unpenalised_nll(model, p):
    f, _ = model.negll(p)
    pen, _ = model.penalty(p)
    return f - pen


def fit_select(df, meta, verbose=False, write_cb=None, second_start_limit=300.0, **kw):
    """Fit the 'conv' structure (heteroscedastic Gaussian core convolved with an eta-independent
    non-parametric distortion: eps = sigma(eta) Z + Delta).  If time allows, also fit the 'scale'
    structure (non-parametric shape scaled by t(eta): eps = t(eta) * Z') and switch to it only when it
    fits decisively better (log-likelihood gain > SWITCH_NATS).  In simulations the more flexible
    'scale' model typically gains ~10 nats even when 'conv' is true, but > 40 nats when 'scale' is
    true with strongly eta-dependent spread; the development surveys favour 'conv'."""
    p_c, m_c, info_c = fit(df, meta, structure='conv', verbose=verbose, write_cb=write_cb, **kw)
    if write_cb is not None:
        write_cb(p_c)
    if info_c.get('timeup') or time.time() - T_START > second_start_limit:
        return p_c, m_c, dict(info_c, chosen='conv', reason='time')
    try:
        nll_c = unpenalised_nll(m_c, p_c)
        p_s, m_s, info_s = fit(df, meta, structure='scale', verbose=verbose, **kw)
        if info_s.get('timeup'):
            return p_c, m_c, dict(info_c, chosen='conv', reason='scale fit timed out')
        nll_s = unpenalised_nll(m_s, p_s)
    except TimeUp:
        return p_c, m_c, dict(info_c, chosen='conv', reason='time')
    SWITCH_NATS = 25.0
    if verbose:
        print('conv: a=%.4f b=%.4f nll=%.3f | scale: a=%.4f b=%.4f nll=%.3f' % (p_c[0], p_c[1], nll_c,
              p_s[0], p_s[1], nll_s), flush=True)
    if nll_c - nll_s > SWITCH_NATS:
        return p_s, m_s, dict(info_s, chosen='scale', nll_c=nll_c, nll_s=nll_s, alt=(p_c[0], p_c[1]))
    return p_c, m_c, dict(info_c, chosen='conv', nll_c=nll_c, nll_s=nll_s, alt=(p_s[0], p_s[1]))


def write_out(path, a, b):
    with open(path, 'w') as f:
        json.dump(dict(zero_point=float(a), slope=float(b)), f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()
    df = pd.read_csv(os.path.join(args.data_dir, 'galaxies.csv'))
    with open(os.path.join(args.data_dir, 'survey.json')) as f:
        meta = json.load(f)
    df = df.dropna(subset=['cz', 'mag', 'mag_err', 'logw', 'logw_err']).reset_index(drop=True)
    p, model, info = fit_select(df, meta, verbose=args.verbose,
                                write_cb=lambda q: write_out(args.output, q[0], q[1]))
    write_out(args.output, p[0], p[1])
    if args.verbose:
        print(dict(zero_point=float(p[0]), slope=float(p[1])),
              {k: v for k, v in info.items() if k not in ('H', 'p', 'free')}, 'elapsed %.1f' % (time.time() - T_START))


if __name__ == '__main__':
    main()

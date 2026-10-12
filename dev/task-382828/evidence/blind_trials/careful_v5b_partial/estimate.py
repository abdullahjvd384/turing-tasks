#!/usr/bin/env python3
"""Tully-Fisher calibration by semi-parametric maximum likelihood.

Generative model (TASK.md):
  population density  n(r, eta, M) ~ r^2 * phi(eta) * f(M - a - b (eta - 2.5) | eta)
  cz   = r + N(0, sigma_v)
  mag  = M + 5 log10 r + 15 + N(0, mag_err)
  logw = eta + N(0, logw_err)
  selection: mag <= mag_limit, cz_min <= cz <= cz_max.

Free functions:
  phi(eta)      line-width function: log phi piecewise linear on nodes every 0.03 dex.
  f(eps | eta)  scatter density:  f = sum_t B_t(eta) g_t(eps / s(eta)) / s(eta)
                s(eta) = exp(ls0 + ls1 (eta - 2.5)) is a scale function (fitted in a first,
                Gaussian stage), B_t are hat functions on a few eta knots and every g_t is a
                free zero-mean density whose log is a cubic spline (penalised towards a
                Gaussian shape and towards smooth variation across knots).

The exact likelihood of (cz, mag, logw | selected) is evaluated on an (eta, M) grid on which it
is linear in the population density P(eta, M) = phi(eta) f(M - line(eta) | eta):

  L_i = sum_jk A_i[j] H_i[k] P[j,k] / sum_jk P[j,k] V(M_k; mag_err_i)

A_i: line-width error kernel; H_i: distance kernel (r^2 volume weight x peculiar-velocity
Gaussian) convolved with the magnitude error; V: selection-weighted volume (magnitude limit on
the measured magnitude, cz window on the measured cz).
"""
import os
import sys
import time

os.environ.setdefault("NUMBA_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
if "NUMBA_CACHE_DIR" not in os.environ:
    import tempfile
    os.environ["NUMBA_CACHE_DIR"] = os.path.join(tempfile.gettempdir(), "tf_numba_cache_%d" % os.getpid())

import argparse
import json
import math

import numpy as np
from numba import njit, prange
from scipy import sparse
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.special import ndtr

LN10_5 = math.log(10.0) / 5.0
SQ2PI = math.sqrt(2.0 * math.pi)


# ----------------------------------------------------------------------------
# per-galaxy kernels
# ----------------------------------------------------------------------------
@njit(cache=False)
def _kernel_build(cz, m, sm, w, sw, sigv, eta0, heta, neta, M0, hM, nM, xmax, nsw, nsm,
                  max_js, max_ks, trim):
    """Per-galaxy kernels on (strided) grid nodes.

    A_i[jj] at eta node jlo+js*jj : line-width error kernel
    H_i[kk] at M node  klo+ks*kk : distance (r^2 volume weight x peculiar velocity) and
                                   magnitude-error kernel
    Both are normalised to unit sum (parameter independent constants)."""
    n = cz.shape[0]
    jlo = np.empty(n, np.int64)
    jn = np.empty(n, np.int64)
    js = np.empty(n, np.int64)
    klo = np.empty(n, np.int64)
    kn = np.empty(n, np.int64)
    ks = np.empty(n, np.int64)
    joff = np.empty(n + 1, np.int64)
    koff = np.empty(n + 1, np.int64)
    joff[0] = 0
    koff[0] = 0
    for i in range(n):
        st = int(math.floor(sw[i] / (1.5 * heta)))
        if st < 1:
            st = 1
        if st > max_js:
            st = max_js
        a = int(math.ceil((w[i] - nsw * sw[i] - eta0) / heta))
        b = int(math.floor((w[i] + nsw * sw[i] - eta0) / heta))
        if a < 0:
            a = 0
        if b > neta - 1:
            b = neta - 1
        if b < a:
            a = int(round((w[i] - eta0) / heta))
            if a < 0:
                a = 0
            if a > neta - 1:
                a = neta - 1
            b = a
        js[i] = st
        jlo[i] = a
        jn[i] = (b - a) // st + 1
        joff[i + 1] = joff[i] + jn[i]
        st = int(math.floor(sm[i] / (2.0 * hM)))
        if st < 1:
            st = 1
        if st > max_ks:
            st = max_ks
        rlo = max(cz[i] - xmax * sigv, 0.15 * cz[i])
        rhi = cz[i] + xmax * sigv
        Mb = m[i] - 5.0 * math.log10(rhi) - 15.0 - nsm * sm[i]
        Mf = m[i] - 5.0 * math.log10(rlo) - 15.0 + nsm * sm[i]
        a = int(math.ceil((Mb - M0) / hM))
        b = int(math.floor((Mf - M0) / hM))
        if a < 0:
            a = 0
        if b > nM - 1:
            b = nM - 1
        if b < a:
            b = a
        ks[i] = st
        klo[i] = a
        kn[i] = (b - a) // st + 1
        koff[i + 1] = koff[i] + kn[i]
    A = np.zeros(joff[n])
    H = np.zeros(koff[n])
    jw = 0
    kw = 0
    for i in range(n):
        # ---- line-width kernel
        tot = 0.0
        jb = joff[i]
        for jj in range(jn[i]):
            eta = eta0 + (jlo[i] + js[i] * jj) * heta
            z = (w[i] - eta) / sw[i]
            v = math.exp(-0.5 * z * z)
            A[jb + jj] = v
            tot += v
        if tot <= 0.0:
            for jj in range(jn[i]):
                A[jb + jj] = 1.0
            tot = float(jn[i])
        joff[i] = jw
        for jj in range(jn[i]):
            A[jw + jj] = A[jb + jj] / tot
        jw += jn[i]
        # ---- distance + magnitude kernel
        rlo = max(cz[i] - xmax * sigv, 0.15 * cz[i])
        rhi = cz[i] + xmax * sigv
        dr = 0.6 * sm[i] * LN10_5 * rlo
        if dr > 0.2 * sigv:
            dr = 0.2 * sigv
        nr = int(math.ceil((rhi - rlo) / dr)) + 1
        if nr > 4000:
            nr = 4000
        dr = (rhi - rlo) / (nr - 1)
        tot = 0.0
        base = koff[i]
        st = ks[i]
        step = st * hM
        Mbase = M0 + klo[i] * hM
        for q in range(nr):
            r = rlo + q * dr
            x = (cz[i] - r) / sigv
            wt = r * r * math.exp(-0.5 * x * x)
            if q == 0 or q == nr - 1:
                wt *= 0.5
            Mc = m[i] - 5.0 * math.log10(r) - 15.0
            ka = int(math.ceil((Mc - nsm * sm[i] - Mbase) / step))
            kb = int(math.floor((Mc + nsm * sm[i] - Mbase) / step))
            if ka < 0:
                ka = 0
            if kb > kn[i] - 1:
                kb = kn[i] - 1
            for kk in range(ka, kb + 1):
                z = (Mbase + kk * step - Mc) / sm[i]
                v = wt * math.exp(-0.5 * z * z)
                H[base + kk] += v
                tot += v
        if tot <= 0.0:
            for kk in range(kn[i]):
                H[base + kk] = 1.0
            tot = float(kn[i])
        hmax = 0.0
        for kk in range(kn[i]):
            if H[base + kk] > hmax:
                hmax = H[base + kk]
        thr = trim * hmax
        ka = 0
        while ka < kn[i] - 1 and H[base + ka] < thr:
            ka += 1
        kb = kn[i] - 1
        while kb > ka and H[base + kb] < thr:
            kb -= 1
        tot = 0.0
        for kk in range(ka, kb + 1):
            tot += H[base + kk]
        koff[i] = kw
        for kk in range(ka, kb + 1):
            H[kw + kk - ka] = H[base + kk] / tot
        klo[i] = klo[i] + ka * st
        kn[i] = kb - ka + 1
        kw += kn[i]
    joff[n] = jw
    koff[n] = kw
    return jlo, jn, js, joff, A[:jw].copy(), klo, kn, ks, koff, H[:kw].copy()


@njit(cache=False, fastmath=True)
def _loglik_range(i0, i1, P, A, H, jlo, jn, js, joff, klo, kn, ks, koff, G, wgt, Lout):
    """sum_i wgt_i log L_i with L_i = sum_jk A_ij H_ik P_jk ; G += wgt_i dlogL_i/dP."""
    total = 0.0
    for i in range(i0, i1):
        L = 0.0
        j0 = jlo[i]
        k0 = klo[i]
        nk = kn[i]
        ho = koff[i]
        sj = js[i]
        sk = ks[i]
        for jj in range(jn[i]):
            s = 0.0
            row = P[j0 + sj * jj]
            if sk == 1:
                for kk in range(nk):
                    s += H[ho + kk] * row[k0 + kk]
            else:
                for kk in range(nk):
                    s += H[ho + kk] * row[k0 + sk * kk]
            L += A[joff[i] + jj] * s
        if L < 1e-300:
            L = 1e-300
        Lout[i] = L
        total += wgt[i] * math.log(L)
        inv = wgt[i] / L
        for jj in range(jn[i]):
            f = A[joff[i] + jj] * inv
            row = G[j0 + sj * jj]
            if sk == 1:
                for kk in range(nk):
                    row[k0 + kk] += f * H[ho + kk]
            else:
                for kk in range(nk):
                    row[k0 + sk * kk] += f * H[ho + kk]
    return total


@njit(cache=False, parallel=True)
def _loglik_pass(P, A, H, jlo, jn, js, joff, klo, kn, ks, koff, G2, wgt, nthr, Lout):
    n = jlo.shape[0]
    tot = np.zeros(nthr)
    for th in prange(nthr):
        i0 = (n * th) // nthr
        i1 = (n * (th + 1)) // nthr
        tot[th] = _loglik_range(i0, i1, P, A, H, jlo, jn, js, joff, klo, kn, ks, koff, G2[th], wgt, Lout)
    return tot.sum()


@njit(cache=False)
def _knot_interval(e, knots):
    T = knots.shape[0]
    if e <= knots[0]:
        return 0, 0.0
    if e >= knots[T - 1]:
        return T - 2, 1.0
    t0 = 0
    while knots[t0 + 1] < e:
        t0 += 1
    return t0, (e - knots[t0]) / (knots[t0 + 1] - knots[t0])


@njit(cache=False)
def _forward(a, b, ls0, ls1, tab, mt, eta, Mg, knots, x0, hx, F):
    """F[j,k] = sum_t B_t(eta_j) g_t((M_k - line_j)/s_j + m_t) / s_j  (g_t tabulated, linear interp)."""
    neta = eta.shape[0]
    nM = Mg.shape[0]
    nx = tab.shape[1]
    for j in range(neta):
        e = eta[j]
        t0, w1 = _knot_interval(e, knots)
        line = a + b * (e - 2.5)
        s = math.exp(ls0 + ls1 * (e - 2.5))
        for k in range(nM):
            val = 0.0
            ee = (Mg[k] - line) / s
            for tt in range(2):
                t = t0 + tt
                B = (1.0 - w1) if tt == 0 else w1
                if B == 0.0:
                    continue
                u = (ee + mt[t] - x0) / hx
                if u <= 0.0 or u >= nx - 1:
                    continue
                iu = int(u)
                fr = u - iu
                val += B * (tab[t, iu] * (1.0 - fr) + tab[t, iu + 1] * fr)
            F[j, k] = val / s


@njit(cache=False)
def _backward(a, b, ls0, ls1, tab, mt, eta, Mg, knots, x0, hx, Q, gtab, gm):
    """Given Q = dObj/dF accumulate gradients wrt table, m_t; return (ga, gb, gls0, gls1)."""
    neta = eta.shape[0]
    nM = Mg.shape[0]
    nx = tab.shape[1]
    ga = 0.0
    gb = 0.0
    g0 = 0.0
    g1 = 0.0
    for j in range(neta):
        e = eta[j]
        t0, w1 = _knot_interval(e, knots)
        line = a + b * (e - 2.5)
        s = math.exp(ls0 + ls1 * (e - 2.5))
        gls = 0.0
        for k in range(nM):
            q = Q[j, k]
            if q == 0.0:
                continue
            ee = (Mg[k] - line) / s
            for tt in range(2):
                t = t0 + tt
                B = (1.0 - w1) if tt == 0 else w1
                if B == 0.0:
                    continue
                u = (ee + mt[t] - x0) / hx
                if u <= 0.0 or u >= nx - 1:
                    continue
                iu = int(u)
                fr = u - iu
                qb = q * B / s
                gtab[t, iu] += qb * (1.0 - fr)
                gtab[t, iu + 1] += qb * fr
                val = tab[t, iu] * (1.0 - fr) + tab[t, iu + 1] * fr
                ds = qb * (tab[t, iu + 1] - tab[t, iu]) / hx  # d/du
                gm[t] += ds
                ga -= ds / s
                gb -= ds * (e - 2.5) / s
                gls += -ds * ee - qb * val
        g0 += gls
        g1 += gls * (e - 2.5)
    return ga, gb, g0, g1


# ----------------------------------------------------------------------------
# selection volume
# ----------------------------------------------------------------------------
def selection_volume(Mg, sig_list, mag_limit, cz_min, cz_max, sigv):
    """V[s,k] = int dr r^2 S(r) Phi((mlim - mu(r) - M_k)/sig_s), arbitrary units."""
    rlo = max(cz_min - 7.0 * sigv, 1.0)
    rhi = cz_max + 7.0 * sigv
    mu_lo = 5.0 * np.log10(rlo) + 15.0
    mu_hi = 5.0 * np.log10(rhi) + 15.0
    dmu = 0.0005
    mu = np.arange(mu_lo, mu_hi + dmu, dmu)
    r = 10.0 ** ((mu - 15.0) / 5.0)
    S = ndtr((cz_max - r) / sigv) - ndtr((cz_min - r) / sigv)
    integrand = r ** 3 * LN10_5 * S  # r^2 dr = r^3 ln10/5 dmu
    Wc = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * dmu)])
    Wc = Wc / Wc[-1]
    z = np.linspace(-6.0, 6.0, 97)
    wz = np.exp(-0.5 * z * z)
    wz /= wz.sum()
    V = np.empty((len(sig_list), len(Mg)))
    for s, sig in enumerate(sig_list):
        x = (mag_limit - Mg)[:, None] - sig * z[None, :]
        V[s] = (np.interp(x, mu, Wc, left=0.0, right=1.0) * wz[None, :]).sum(axis=1)
    return V


# ----------------------------------------------------------------------------
# the model
# ----------------------------------------------------------------------------
class TFModel:
    def __init__(self, cz, mag, mag_err, logw, logw_err, survey, cfg=None, weights=None):
        cfg = dict(cfg or {})
        self.cfg = cfg
        self.cz = np.ascontiguousarray(cz, dtype=np.float64)
        self.m = np.ascontiguousarray(mag, dtype=np.float64)
        self.sm = np.ascontiguousarray(mag_err, dtype=np.float64)
        self.w = np.ascontiguousarray(logw, dtype=np.float64)
        self.sw = np.ascontiguousarray(logw_err, dtype=np.float64)
        self.n = len(self.cz)
        self.wgt = np.ones(self.n) if weights is None else np.ascontiguousarray(weights, dtype=np.float64)
        self.mlim = float(survey["mag_limit"])
        self.czmin = float(survey["cz_min"])
        self.czmax = float(survey["cz_max"])
        self.sigv = float(survey["sigma_v"])

        # ---- grids
        self.heta = float(cfg.get("heta", min(0.01, max(0.004, 0.8 * self.sw.min()))))
        eta_lo = self.w.min() - 0.10
        eta_hi = self.w.max() + 0.10
        self.neta = int(math.ceil((eta_hi - eta_lo) / self.heta)) + 1
        self.eta0 = eta_lo
        self.eta = self.eta0 + self.heta * np.arange(self.neta)

        self.hM = float(cfg.get("hM", min(0.025, max(0.01, 0.8 * self.sm.min()))))
        xmax = 5.5
        Mz = self.m - 5.0 * np.log10(self.cz) - 15.0
        self.Mz = Mz
        rlo = np.maximum(self.cz - xmax * self.sigv, 0.15 * self.cz)
        Mfaint = self.m - 5.0 * np.log10(rlo) - 15.0 + 5.0 * self.sm
        M_lo = Mz.min() - 1.0
        M_hi = max(Mfaint.max(), self.mlim - 5.0 * np.log10(self.czmin) - 15.0 + 2.0) + 0.3
        self.nM = int(math.ceil((M_hi - M_lo) / self.hM)) + 1
        self.M0 = M_lo
        self.Mg = self.M0 + self.hM * np.arange(self.nM)

        # ---- kernels
        (self.jlo, self.jn, self.js, self.joff, self.A,
         self.klo, self.kn, self.ks, self.koff, self.H) = _kernel_build(
            self.cz, self.m, self.sm, self.w, self.sw, self.sigv, self.eta0, self.heta, self.neta,
            self.M0, self.hM, self.nM, xmax, float(cfg.get("nsw", 6.0)), 5.0,
            int(cfg.get("max_js", 2)), int(cfg.get("max_ks", 2)), float(cfg.get("trim", 2e-5)))
        self.nthr = int(cfg.get("nthr", 2))
        self.Li = np.zeros(self.n)

        # ---- selection volume (mag_err rounded to 0.0005)
        sr = np.round(self.sm / 0.0005) * 0.0005
        self.sig_list, inv = np.unique(sr, return_inverse=True)
        self.sig_count = np.bincount(inv, weights=self.wgt, minlength=len(self.sig_list))
        self.V = selection_volume(self.Mg, self.sig_list, self.mlim, self.czmin, self.czmax, self.sigv)

        # ---- eta knots of the scatter shape
        self.knots = np.asarray(cfg.get("knots", [1.95, 2.15, 2.35, 2.55, 2.75, 2.95]), dtype=np.float64)
        self.T = len(self.knots)

        # ---- phi basis: log phi piecewise linear on coarse nodes
        dphi = float(cfg.get("dphi", 0.03))
        self.nphi = int(math.ceil((self.eta[-1] - self.eta[0]) / dphi)) + 1
        self.phi_nodes = np.linspace(self.eta[0], self.eta[-1], self.nphi)
        pos = (self.eta - self.eta[0]) / (self.phi_nodes[1] - self.phi_nodes[0])
        i0 = np.clip(np.floor(pos).astype(int), 0, self.nphi - 2)
        self.phi_i0 = i0
        self.phi_w1 = pos - i0

        # penalties
        self.rho3 = float(cfg.get("rho3", 1.0))
        self.rho2 = float(cfg.get("rho2", 1.0))
        self.rho_knot = float(cfg.get("rho_knot", 1.0))
        self.rho_phi = float(cfg.get("rho_phi", 1.0))
        self.rho_m = float(cfg.get("rho_m", 1.0))
        self.bg = float(cfg.get("bg", 1e-12))
        self.nfev = 0
        self.trace = []
        self.shape_ready = False

    # ------------------------------------------------------------------
    # scatter-shape basis (standardised coordinate u = eps / s(eta))
    # ------------------------------------------------------------------
    def setup_shape(self, ulo, uhi):
        cfg = self.cfg
        ulo = min(ulo, -6.0)
        uhi = max(uhi, 6.0)
        self.hx = float(cfg.get("hx", 0.005))
        self.x0 = ulo
        self.nx = int(math.ceil((uhi - ulo) / self.hx)) + 1
        self.xg = self.x0 + self.hx * np.arange(self.nx)
        x1 = self.xg[-1]
        # spline knots: fine in the core, coarser in the tails
        dcore = float(cfg.get("du_core", 0.4))
        dtail = float(cfg.get("du_tail", 0.8))
        ucore = float(cfg.get("u_core", 3.2))
        core = np.arange(-ucore, ucore + 1e-9, dcore)
        left = np.arange(-ucore - dtail, self.x0, -dtail)[::-1]
        right = np.arange(ucore + dtail, x1, dtail)
        inner = np.concatenate([left, core, right])
        inner = inner[(inner > self.x0 + 0.3 * dtail) & (inner < x1 - 0.3 * dtail)]
        tk = np.concatenate([[self.x0] * 4, inner, [x1] * 4])
        self.tk = tk
        self.K = len(tk) - 4
        xe = np.clip(self.xg, tk[0], tk[-1])
        self.S = sparse.csr_matrix(BSpline.design_matrix(xe, tk, 3))
        self.ST = sparse.csr_matrix(self.S.T)
        bs = BSpline(tk, np.eye(self.K), 3)
        # third-derivative penalty (piecewise constant on knot intervals)
        brk = np.unique(tk)
        mid = 0.5 * (brk[1:] + brk[:-1])
        hlen = np.diff(brk)
        D3 = bs.derivative(3)(mid)
        self.Om3 = D3.T @ (hlen[:, None] * D3)
        # positive-curvature penalty evaluated on a dense set of points
        uq = np.arange(self.x0 + 0.05, x1, 0.1)
        self.D2 = bs.derivative(2)(uq)
        self.w2 = 0.1
        # across-knot penalty: centred log-shape on the core region
        uc = np.arange(-4.0, 4.0 + 1e-9, 0.1)
        Sc = bs(uc)
        Sc = Sc - Sc.mean(axis=0, keepdims=True)
        self.Omk = Sc.T @ Sc * 0.1
        # Gaussian shape coefficients
        ug = np.linspace(self.x0, x1, 2000)
        self.beta_gauss = np.linalg.lstsq(bs(ug), -0.5 * ug ** 2, rcond=None)[0]
        self.shape_ready = True
        # parameter layout
        self.i_ab = slice(0, 2)
        self.i_ls = slice(2, 4)
        self.i_beta = slice(4, 4 + self.T * self.K)
        self.i_lam = slice(4 + self.T * self.K, 4 + self.T * self.K + self.nphi)
        self.npar = 4 + self.T * self.K + self.nphi

    def pack(self, a, b, ls0, ls1, beta, lam):
        return np.concatenate([[a, b, ls0, ls1], np.ravel(beta), lam])

    def unpack(self, x):
        return x[0], x[1], x[2], x[3], x[self.i_beta].reshape(self.T, self.K), x[self.i_lam]

    def initial_line(self):
        p = np.polyfit(self.Mz, self.w, 1)
        b0 = 1.0 / p[0]
        a0 = (2.5 - p[1]) / p[0]
        # guard against absurd starting values
        if not (-15.0 < b0 < -2.0):
            b0 = -7.0
            a0 = float(np.median(self.Mz - b0 * (self.w - 2.5)))
        return a0, b0

    def initial_lam(self, b0):
        hw = 0.5 * (self.phi_nodes[1] - self.phi_nodes[0])
        hist, _ = np.histogram(self.w, bins=np.concatenate([self.phi_nodes - hw, [self.phi_nodes[-1] + hw]]))
        lam = np.log(hist + 1.0) + 0.6 * b0 * (self.phi_nodes - 2.5) * math.log(10.0)
        ker = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2)
        ker /= ker.sum()
        lam = np.convolve(np.pad(lam, 4, mode="edge"), ker, mode="valid")
        return lam - lam.max()

    # -------- model pieces
    def shape_tables(self, beta):
        z = (self.S @ beta.T).T  # T x nx
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        mt = p @ self.xg
        return p, mt

    def phi_fine(self, lam):
        l = lam[self.phi_i0] * (1.0 - self.phi_w1) + lam[self.phi_i0 + 1] * self.phi_w1
        return np.exp(l - l.max())

    def density(self, x):
        a, b, ls0, ls1, beta, lam = self.unpack(x)
        p, mt = self.shape_tables(beta)
        tab = np.ascontiguousarray(p / self.hx)
        phi = self.phi_fine(lam)
        F = np.zeros((self.neta, self.nM))
        _forward(a, b, ls0, ls1, tab, mt, self.eta, self.Mg, self.knots, self.x0, self.hx, F)
        return phi[:, None] * (F + self.bg)

    def objective(self, x):
        self.nfev += 1
        a, b, ls0, ls1, beta, lam = self.unpack(x)
        p, mt = self.shape_tables(beta)
        tab = np.ascontiguousarray(p / self.hx)
        phi = self.phi_fine(lam)
        F = np.zeros((self.neta, self.nM))
        _forward(a, b, ls0, ls1, tab, mt, self.eta, self.Mg, self.knots, self.x0, self.hx, F)
        Fb = F + self.bg
        P = phi[:, None] * Fb
        G2 = np.zeros((self.nthr,) + P.shape)
        ll = _loglik_pass(P, self.A, self.H, self.jlo, self.jn, self.js, self.joff,
                          self.klo, self.kn, self.ks, self.koff, G2, self.wgt, self.nthr, self.Li)
        G = G2.sum(axis=0)
        Psi = P.sum(axis=0)
        norm = self.V @ Psi
        ll -= float(self.sig_count @ np.log(norm))
        G -= ((self.sig_count / norm) @ self.V)[None, :]
        # gradients of the log-likelihood
        gF = G * phi[:, None]
        gphi = (G * Fb).sum(axis=1) * phi
        glam = np.bincount(self.phi_i0, weights=gphi * (1.0 - self.phi_w1), minlength=self.nphi) \
            + np.bincount(self.phi_i0 + 1, weights=gphi * self.phi_w1, minlength=self.nphi)
        gtab = np.zeros_like(tab)
        gm = np.zeros(self.T)
        ga, gb, g0, g1 = _backward(a, b, ls0, ls1, tab, mt, self.eta, self.Mg, self.knots, self.x0, self.hx,
                                   gF, gtab, gm)
        obj = -ll
        # penalty on the shift of the shapes (keeps them centred in the table)
        obj += self.rho_m * float((mt ** 2).sum())
        gm_tot = -gm + 2.0 * self.rho_m * mt
        gp = -gtab / self.hx + gm_tot[:, None] * self.xg[None, :]
        gz = p * (gp - (p * gp).sum(axis=1, keepdims=True))
        gbeta = (self.ST @ gz.T).T
        glam = -glam
        # penalties on the log-shapes
        if self.rho3 > 0:
            ob = beta @ self.Om3
            obj += self.rho3 * float((ob * beta).sum())
            gbeta += 2.0 * self.rho3 * ob
        if self.rho2 > 0:
            c = np.maximum(beta @ self.D2.T, 0.0)
            obj += self.rho2 * self.w2 * float((c ** 2).sum())
            gbeta += 2.0 * self.rho2 * self.w2 * (c @ self.D2)
        if self.rho_knot > 0 and self.T > 2:
            d2 = beta[2:] - 2.0 * beta[1:-1] + beta[:-2]
            od = d2 @ self.Omk
            obj += self.rho_knot * float((od * d2).sum())
            g = 2.0 * self.rho_knot * od
            gbeta[2:] += g
            gbeta[1:-1] -= 2.0 * g
            gbeta[:-2] += g
        if self.rho_phi > 0:
            d2 = lam[2:] - 2 * lam[1:-1] + lam[:-2]
            obj += self.rho_phi * float((d2 ** 2).sum())
            g = 2 * self.rho_phi * d2
            glam[2:] += g
            glam[1:-1] -= 2 * g
            glam[:-2] += g
        grad = np.concatenate([[-ga, -gb, -g0, -g1], gbeta.ravel(), glam])
        self.last_ll = ll
        return obj / self.n, grad / self.n

    # -------- optimisation
    def minimise(self, x0, free, maxiter=500, deadline=None, verbose=False, tag="", trace=False):
        """L-BFGS on the parameters flagged in the boolean mask `free`."""
        x_full = x0.copy()
        idx = np.where(free)[0]
        t0 = time.time()

        class _Stop(Exception):
            pass

        best = {"x": x0[idx].copy(), "f": np.inf}

        def fun(xs):
            x_full[idx] = xs
            f, g = self.objective(x_full)
            if not np.isfinite(f):
                return 1e30, np.zeros(len(idx))
            if f < best["f"]:
                best["f"] = f
                best["x"] = xs.copy()
            if deadline is not None and time.time() > deadline:
                raise _Stop()
            return f, g[idx]

        def cb(xk):
            if trace:
                x_full[idx] = xk
                q = self.scatter_quantiles(x_full)
                self.trace.append((self.nfev, time.time() - t0, best["f"], x_full[0], x_full[1]) + tuple(np.ravel(q)))

        xs = x0[idx].copy()
        nit = 0
        msg = ""
        try:
            for attempt in range(6):
                left = maxiter - nit
                if left <= 0:
                    break
                res = minimize(fun, xs, jac=True, method="L-BFGS-B", callback=cb,
                               options=dict(maxiter=left, maxfun=int(left * 1.3) + 20, ftol=1e-12, gtol=1e-9,
                                            maxcor=30))
                nit += int(res.nit)
                msg = str(res.message)
                xs = best["x"].copy()
                if "ABNORMAL" not in msg:
                    break
        except _Stop:
            xs = best["x"]
            msg = "deadline"
        x_full[idx] = xs
        if verbose:
            print("%s nfev=%d nit=%d %s obj=%.8f %.1fs" % (tag, self.nfev, nit, msg, best["f"], time.time() - t0),
                  file=sys.stderr)
        self.message = msg
        return x_full

    def fit_full(self, maxiter=500, maxiter1=200, deadline=None, verbose=False, trace=False):
        """Stage 1: Gaussian scatter with log-linear scale.  Stage 2: free shapes."""
        a0, b0 = self.initial_line()
        # crude scale and standardised residual range for the shape support (stage 1 uses a wide table)
        if not self.shape_ready:
            self.setup_shape(-12.0, 12.0)
        lam0 = self.initial_lam(b0)
        beta0 = np.tile(self.beta_gauss, (self.T, 1))
        x = self.pack(a0, b0, math.log(0.45), 0.0, beta0, lam0)
        free = np.zeros(self.npar, bool)
        free[self.i_ab] = True
        free[self.i_ls] = True
        free[self.i_lam] = True
        x = self.minimise(x, free, maxiter=maxiter1, deadline=deadline, verbose=verbose, tag="stage1")
        self.x_stage1 = x.copy()
        a1, b1, ls0, ls1 = x[0], x[1], x[2], x[3]
        # support of the shapes from the standardised residuals about the stage-1 relation
        res = (self.Mz - (a1 + b1 * (self.w - 2.5))) / np.exp(ls0 + ls1 * (self.w - 2.5))
        ulo = float(np.floor(res.min() - 1.5))
        uhi = float(np.ceil(res.max() + 1.5))
        ulo = max(ulo, -40.0)
        uhi = min(uhi, 40.0)
        lam1 = x[self.i_lam].copy()
        self.setup_shape(ulo, uhi)
        beta0 = np.tile(self.beta_gauss, (self.T, 1))
        x = self.pack(a1, b1, ls0, ls1, beta0, lam1)
        free = np.ones(self.npar, bool)
        free[self.i_ls] = False
        x = self.minimise(x, free, maxiter=maxiter, deadline=deadline, verbose=verbose, tag="stage2", trace=trace)
        self.x = x
        return x

    # -------- results
    def shape_cdfs(self, x):
        """CDF of each knot shape as a function of u = eps/s on the table grid (shifted to zero mean)."""
        a, b, ls0, ls1, beta, lam = self.unpack(x)
        p, mt = self.shape_tables(beta)
        cdf = np.cumsum(p, axis=1) - 0.5 * p
        return cdf, mt

    def scatter_quantiles(self, x, etas=(2.35, 2.55, 2.75), probs=(0.1, 0.9)):
        a, b, ls0, ls1, beta, lam = self.unpack(x)
        cdf, mt = self.shape_cdfs(x)
        ug = np.linspace(self.x0 - 1.0, self.xg[-1] + 1.0, 8001)
        out = []
        for e in etas:
            t0, w1 = _knot_interval(e, self.knots)
            c = np.zeros_like(ug)
            for t, B in ((t0, 1.0 - w1), (t0 + 1, w1)):
                if B == 0.0:
                    continue
                # value of the shape variable at table node x is u = x - m_t
                c += B * np.interp(ug, self.xg - mt[t], cdf[t], left=0.0, right=1.0)
            s = math.exp(ls0 + ls1 * (e - 2.5))
            out.append([float(s * np.interp(pr, c, ug)) for pr in probs])
        return out

    def results(self, x):
        return dict(zero_point=float(x[0]), slope=float(x[1]), scatter_quantiles=self.scatter_quantiles(x))


def run(data_dir, cfg=None, deadline=None, verbose=False, maxiter=600):
    import pandas as pd
    d = pd.read_csv(os.path.join(data_dir, "galaxies.csv"))
    with open(os.path.join(data_dir, "survey.json")) as fh:
        survey = json.load(fh)
    model = TFModel(d["cz"].values, d["mag"].values, d["mag_err"].values, d["logw"].values, d["logw_err"].values,
                    survey, cfg=cfg)
    x = model.fit_full(maxiter=maxiter, deadline=deadline, verbose=verbose)
    return model, x


def main():
    t_start = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    model, x = run(args.data_dir, deadline=t_start + 400.0, verbose=args.verbose)
    res = model.results(x)
    with open(args.output, "w") as fh:
        json.dump(res, fh)
    if args.verbose:
        print(json.dumps(res), "time %.1f" % (time.time() - t_start), file=sys.stderr)


if __name__ == "__main__":
    main()

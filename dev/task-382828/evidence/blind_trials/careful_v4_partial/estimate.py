#!/usr/bin/env python3
"""Tully-Fisher calibration by semi-parametric (sieve) maximum likelihood.

Model (all integrals done on fixed grids):
  population density  g(eta, M) = phi(eta) * f(M | eta)
  f(M | eta)  = density of  a + b (eta-2.5) + eps,  eps = s(eta) * (z - mu_q(eta)) / sd_q(eta)
                where z ~ q_eta(z) = exp(sum_k B_k(z) (alpha_k + beta_k x)) / norm   (log-spline sieve)
                so that eps has mean exactly 0 and sd exactly s(eta) at every eta.
  log s(eta)  = cubic P-spline,  log phi(eta) = cubic P-spline.
  observables: cz = r + N(0, sigma_v), mag = M + 5 log10 r + 15 + N(0, mag_err),
               logw = eta + N(0, logw_err);  r uniform in volume (r^2 dr).
  selection : mag <= mag_limit, cz_min <= cz <= cz_max  (likelihood is conditional on it).
"""
import os
for _v in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import sys
import json
import math
import time
import argparse

import numpy as np
from numba import njit, prange
from scipy.optimize import minimize

LN10 = math.log(10.0)
MU_FAC = 5.0 / LN10
SQRT2 = math.sqrt(2.0)


# --------------------------------------------------------------------------------------
# precomputation kernels
# --------------------------------------------------------------------------------------
@njit(cache=False)
def precompute_eta(w, sw, eta0, heta, J, nsig):
    N = len(w)
    lo = np.empty(N, np.int64)
    hi = np.empty(N, np.int64)
    off = np.empty(N + 1, np.int64)
    off[0] = 0
    for i in range(N):
        a = int(math.floor((w[i] - nsig * sw[i] - eta0) / heta))
        b = int(math.ceil((w[i] + nsig * sw[i] - eta0) / heta)) + 1
        if a < 0:
            a = 0
        if b > J:
            b = J
        if b < a:
            b = a
        lo[i] = a
        hi[i] = b
        off[i + 1] = off[i] + (b - a)
    vals = np.empty(off[N])
    for i in range(N):
        for j in range(lo[i], hi[i]):
            d = (w[i] - (eta0 + j * heta)) / sw[i]
            vals[off[i] + j - lo[i]] = math.exp(-0.5 * d * d)
    return lo, hi, off, vals


@njit(cache=False)
def _k_one(czi, mi, smi, sigv, M0, dM, L, rfloor, buf, nsv, ktrim):
    """Kernel K_i(M_l) = int dr r^2 N(cz - r; sigv) N(m - mu(r) - M_l; sm). Returns trimmed (lo, hi)."""
    rlo = czi - nsv * sigv
    if rlo < rfloor:
        rlo = rfloor
    rhi = czi + nsv * sigv
    ulo = math.log(rlo)
    uhi = math.log(rhi)
    du1 = 0.5 * smi / MU_FAC
    du2 = 0.4 * sigv / rhi
    du = du1 if du1 < du2 else du2
    n = int(math.ceil((uhi - ulo) / du)) + 1
    if n < 25:
        n = 25
    du = (uhi - ulo) / (n - 1)
    mu_hi = MU_FAC * uhi + 15.0
    mu_lo = MU_FAC * ulo + 15.0
    l_lo = int(math.floor((mi - mu_hi - 5.5 * smi - M0) / dM))
    l_hi = int(math.ceil((mi - mu_lo + 5.5 * smi - M0) / dM)) + 1
    if l_lo < 0:
        l_lo = 0
    if l_hi > L:
        l_hi = L
    if l_hi < l_lo:
        l_hi = l_lo
    for l in range(l_lo, l_hi):
        buf[l] = 0.0
    for q in range(n):
        u = ulo + q * du
        r = math.exp(u)
        dv = (czi - r) / sigv
        wq = math.exp(3.0 * (u - uhi) - 0.5 * dv * dv)
        if q == 0 or q == n - 1:
            wq *= 0.5
        if wq < 1e-14:
            continue
        Mc = mi - (MU_FAC * u + 15.0)
        a = int(math.floor((Mc - 5.5 * smi - M0) / dM))
        b = int(math.ceil((Mc + 5.5 * smi - M0) / dM)) + 1
        if a < l_lo:
            a = l_lo
        if b > l_hi:
            b = l_hi
        for l in range(a, b):
            d = (M0 + l * dM - Mc) / smi
            buf[l] += wq * math.exp(-0.5 * d * d)
    mx = 0.0
    for l in range(l_lo, l_hi):
        if buf[l] > mx:
            mx = buf[l]
    if mx <= 0.0:
        return l_lo, l_lo
    thr = ktrim * mx
    a = l_lo
    while a < l_hi and buf[a] < thr:
        a += 1
    b = l_hi
    while b > a and buf[b - 1] < thr:
        b -= 1
    inv = 1.0 / mx
    for l in range(a, b):
        buf[l] *= inv
    return a, b


@njit(cache=False)
def precompute_K(cz, m, sm, sigv, M0, dM, L, rfloor, nsv, ktrim):
    N = len(cz)
    lo = np.empty(N, np.int64)
    hi = np.empty(N, np.int64)
    off = np.empty(N + 1, np.int64)
    off[0] = 0
    buf = np.zeros(L)
    for i in range(N):
        a, b = _k_one(cz[i], m[i], sm[i], sigv, M0, dM, L, rfloor, buf, nsv, ktrim)
        lo[i] = a
        hi[i] = b
        off[i + 1] = off[i] + (b - a)
    vals = np.empty(off[N])
    for i in range(N):
        a, b = _k_one(cz[i], m[i], sm[i], sigv, M0, dM, L, rfloor, buf, nsv, ktrim)
        for l in range(a, b):
            vals[off[i] + l - a] = buf[l]
    return lo, hi, off, vals


@njit(cache=False)
def _ncdf(x):
    return 0.5 * math.erfc(-x / SQRT2)


@njit(cache=False)
def precompute_S(smn, mlim, czmin, czmax, sigv, M0, dM, L, rfloor, nsv):
    """S[c, l] = int dr r^2 P(czmin<=cz<=czmax | r) Phi((mlim - mu(r) - M_l)/sm_c)  (arbitrary units)."""
    C = len(smn)
    S = np.zeros((C, L))
    rlo = czmin - nsv * sigv
    if rlo < rfloor:
        rlo = rfloor
    rhi = czmax + nsv * sigv
    ulo = math.log(rlo)
    uhi = math.log(rhi)
    smin = smn[0]
    for c in range(C):
        if smn[c] < smin:
            smin = smn[c]
    du1 = 0.4 * smin / MU_FAC
    du2 = 0.3 * sigv / rhi
    du = du1 if du1 < du2 else du2
    n = int(math.ceil((uhi - ulo) / du)) + 1
    du = (uhi - ulo) / (n - 1)
    for q in range(n):
        u = ulo + q * du
        r = math.exp(u)
        pcz = _ncdf((czmax - r) / sigv) - _ncdf((czmin - r) / sigv)
        wq = math.exp(3.0 * (u - uhi)) * pcz
        if q == 0 or q == n - 1:
            wq *= 0.5
        if wq < 1e-16:
            continue
        mu = MU_FAC * u + 15.0
        for c in range(C):
            sc = smn[c]
            for l in range(L):
                t = (mlim - mu - (M0 + l * dM)) / sc
                if t < -8.0:
                    break
                if t > 8.0:
                    S[c, l] += wq
                else:
                    S[c, l] += wq * _ncdf(t)
    return S


# --------------------------------------------------------------------------------------
# likelihood kernels
# --------------------------------------------------------------------------------------
def _lik_core_impl(G, elo, ehi, eoff, evals, klo, khi, koff, kvals, Sn, ci, ti, wgt, nthr):
    J, L = G.shape
    N = len(elo)
    C = Sn.shape[0]
    Gm = np.zeros(L)
    for j in range(J):
        for l in range(L):
            Gm[l] += G[j, l]
    Zn = np.zeros(C)
    for c in range(C):
        s = 0.0
        for l in range(L):
            s += Sn[c, l] * Gm[l]
        Zn[c] = s
    dGt = np.zeros((nthr, J, L))
    omegat = np.zeros((nthr, C))
    llt = np.zeros(nthr)
    for t in prange(nthr):
        i0 = (N * t) // nthr
        i1 = (N * (t + 1)) // nthr
        for i in range(i0, i1):
            num = 0.0
            ko = koff[i] - klo[i]
            eo = eoff[i] - elo[i]
            for j in range(elo[i], ehi[i]):
                s = 0.0
                for l in range(klo[i], khi[i]):
                    s += G[j, l] * kvals[ko + l]
                num += evals[eo + j] * s
            if num < 1e-300:
                num = 1e-300
            Zi = (1.0 - ti[i]) * Zn[ci[i]] + ti[i] * Zn[ci[i] + 1]
            llt[t] += wgt[i] * (math.log(num) - math.log(Zi))
            omegat[t, ci[i]] += wgt[i] * (1.0 - ti[i]) / Zi
            omegat[t, ci[i] + 1] += wgt[i] * ti[i] / Zi
            inv = wgt[i] / num
            for j in range(elo[i], ehi[i]):
                wj = evals[eo + j] * inv
                for l in range(klo[i], khi[i]):
                    dGt[t, j, l] += wj * kvals[ko + l]
    sub = np.zeros(L)
    ll = 0.0
    for t in range(nthr):
        ll += llt[t]
        for c in range(C):
            for l in range(L):
                sub[l] += omegat[t, c] * Sn[c, l]
    dG = np.zeros((J, L))
    for j in range(J):
        for l in range(L):
            v = -sub[l]
            for t in range(nthr):
                v += dGt[t, j, l]
            dG[j, l] = v
    return ll, dG


lik_core_par = njit(parallel=True, fastmath=True, cache=False)(_lik_core_impl)
lik_core_ser = njit(parallel=False, fastmath=True, cache=False)(_lik_core_impl)


@njit(cache=False)
def _bspl(z, zL, hz, nint):
    """Uniform cubic B-spline: returns (index, w0..w3, d0..d3 (derivs wrt z), tail)"""
    t = (z - zL) / hz
    tail = 0.0
    if t < 0.0:
        tail = t * hz
        t = 0.0
    elif t > nint:
        tail = (t - nint) * hz
        t = float(nint)
    i = int(t)
    if i >= nint:
        i = nint - 1
    u = t - i
    um = 1.0 - u
    w0 = um * um * um / 6.0
    w1 = (3.0 * u * u * u - 6.0 * u * u + 4.0) / 6.0
    w2 = (-3.0 * u * u * u + 3.0 * u * u + 3.0 * u + 1.0) / 6.0
    w3 = u * u * u / 6.0
    d0 = -um * um / 2.0 / hz
    d1 = (3.0 * u * u - 4.0 * u) / 2.0 / hz
    d2 = (-3.0 * u * u + 2.0 * u + 1.0) / 2.0 / hz
    d3 = u * u / 2.0 / hz
    return i, w0, w1, w2, w3, d0, d1, d2, d3, tail


@njit(cache=False)
def forward(a, b, logs, cmat, x, M0, dM, L, zL, hz, nint, zf):
    J = len(x)
    K = nint + 3
    Ng = len(zf)
    dzf = zf[1] - zf[0]
    tslope = -zL
    F = np.zeros((J, L))
    mu = np.empty(J)
    sd = np.empty(J)
    EB = np.zeros((J, K))
    CzB = np.zeros((J, K))
    CvB = np.zeros((J, K))
    lq = np.empty(Ng)
    for j in range(J):
        cj = cmat[j]
        mx = -1e300
        for g in range(Ng):
            i, w0, w1, w2, w3, d0, d1, d2, d3, tail = _bspl(zf[g], zL, hz, nint)
            v = w0 * cj[i] + w1 * cj[i + 1] + w2 * cj[i + 2] + w3 * cj[i + 3]
            lq[g] = v
            if v > mx:
                mx = v
        tot = 0.0
        m1 = 0.0
        for g in range(Ng):
            p = math.exp(lq[g] - mx)
            if g == 0 or g == Ng - 1:
                p *= 0.5
            lq[g] = p
            tot += p
            m1 += p * zf[g]
        m1 /= tot
        var = 0.0
        for g in range(Ng):
            lq[g] /= tot
            dz = zf[g] - m1
            var += lq[g] * dz * dz
        for g in range(Ng):
            p = lq[g]
            i, w0, w1, w2, w3, d0, d1, d2, d3, tail = _bspl(zf[g], zL, hz, nint)
            dz = zf[g] - m1
            dv = dz * dz - var
            EB[j, i] += p * w0
            EB[j, i + 1] += p * w1
            EB[j, i + 2] += p * w2
            EB[j, i + 3] += p * w3
            CzB[j, i] += p * w0 * dz
            CzB[j, i + 1] += p * w1 * dz
            CzB[j, i + 2] += p * w2 * dz
            CzB[j, i + 3] += p * w3 * dz
            CvB[j, i] += p * w0 * dv
            CvB[j, i + 1] += p * w1 * dv
            CvB[j, i + 2] += p * w2 * dv
            CvB[j, i + 3] += p * w3 * dv
        mu[j] = m1
        sdj = math.sqrt(var)
        sd[j] = sdj
        lognorm = mx + math.log(tot * dzf)
        s = math.exp(logs[j])
        scale = sdj / s * dM
        cen = a + b * x[j]
        for l in range(L):
            e = (M0 + l * dM - cen) / s
            z = m1 + sdj * e
            i, w0, w1, w2, w3, d0, d1, d2, d3, tail = _bspl(z, zL, hz, nint)
            v = w0 * cj[i] + w1 * cj[i + 1] + w2 * cj[i + 2] + w3 * cj[i + 3] - tslope * abs(tail)
            v -= lognorm
            if v > -60.0:
                F[j, l] = math.exp(v) * scale
    return F, mu, sd, EB, CzB, CvB


@njit(cache=False)
def backward(Gam, a, b, logs, cmat, x, M0, dM, L, zL, hz, nint, mu, sd, EB, CzB, CvB):
    J = len(x)
    K = nint + 3
    tslope = -zL
    ga = 0.0
    gb = 0.0
    gls = np.zeros(J)
    glphi = np.zeros(J)
    gc = np.zeros((J, K))
    TB = np.zeros(K)
    for j in range(J):
        cj = cmat[j]
        s = math.exp(logs[j])
        cen = a + b * x[j]
        m1 = mu[j]
        sdj = sd[j]
        T0 = 0.0
        T1 = 0.0
        T2 = 0.0
        for k in range(K):
            TB[k] = 0.0
        for l in range(L):
            gam = Gam[j, l]
            if gam == 0.0:
                continue
            e = (M0 + l * dM - cen) / s
            z = m1 + sdj * e
            i, w0, w1, w2, w3, d0, d1, d2, d3, tail = _bspl(z, zL, hz, nint)
            if tail == 0.0:
                D = d0 * cj[i] + d1 * cj[i + 1] + d2 * cj[i + 2] + d3 * cj[i + 3]
            elif tail > 0.0:
                D = -tslope
            else:
                D = tslope
            T0 += gam
            T1 += gam * D
            T2 += gam * D * e
            TB[i] += gam * w0
            TB[i + 1] += gam * w1
            TB[i + 2] += gam * w2
            TB[i + 3] += gam * w3
        f2 = (T2 + T0 / sdj) / (2.0 * sdj)
        for k in range(K):
            gc[j, k] = TB[k] - T0 * EB[j, k] + T1 * CzB[j, k] + f2 * CvB[j, k]
        ga += -(sdj / s) * T1
        gb += -(sdj / s) * x[j] * T1
        gls[j] = -sdj * T2 - T0
        glphi[j] = T0
    return ga, gb, gls, glphi, gc


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def bspline_design(xv, x0, h, nint):
    """Dense design matrix of uniform cubic B-splines (nint intervals -> nint+3 functions), clamped."""
    xv = np.asarray(xv, float)
    t = np.clip((xv - x0) / h, 0.0, nint)
    i = np.minimum(t.astype(np.int64), nint - 1)
    u = t - i
    um = 1.0 - u
    W = np.stack([um ** 3 / 6.0, (3 * u ** 3 - 6 * u ** 2 + 4) / 6.0,
                  (-3 * u ** 3 + 3 * u ** 2 + 3 * u + 1) / 6.0, u ** 3 / 6.0], axis=1)
    B = np.zeros((len(xv), nint + 3))
    rows = np.arange(len(xv))
    for k in range(4):
        B[rows, i + k] += W[:, k]
    return B


def diff_matrix(n, order):
    D = np.eye(n)
    for _ in range(order):
        D = np.diff(D, axis=0)
    return D


LOGS_MIN = math.log(0.03)
LOGS_MAX = math.log(3.0)


class TFModel:
    def __init__(self, cz, mag, mag_err, logw, logw_err, survey, cfg=None, weights=None):
        c = dict(heta_max=0.01, dM_max=0.025, zmax=5.0, hz=0.5, xscale=0.2,
                 hs=0.2, hphi=0.05, nsig_eta=4.0, nsv=5.5, ktrim=1e-7,
                 lam_alpha=3.0, lam_beta=30.0, ridge_beta=3.0, lam_s=3.0, lam_phi=1.0,
                 kappa=0.0, tilt=True, nsm=9, nthr=1)
        if cfg:
            c.update(cfg)
        self.cfg = c
        self.cz = np.ascontiguousarray(cz, float)
        self.m = np.ascontiguousarray(mag, float)
        self.sm = np.ascontiguousarray(np.maximum(mag_err, 1e-3), float)
        self.w = np.ascontiguousarray(logw, float)
        self.sw = np.ascontiguousarray(np.maximum(logw_err, 1e-3), float)
        self.N = len(self.cz)
        self.wgt = np.ones(self.N) if weights is None else np.ascontiguousarray(weights, float)
        self.mlim = float(survey["mag_limit"])
        self.czmin = float(survey["cz_min"])
        self.czmax = float(survey["cz_max"])
        self.sigv = max(float(survey["sigma_v"]), 1.0)
        self.par_ok = c["nthr"] > 1
        self.nfev = 0
        self._setup()

    # ------------------------------------------------------------------
    def _setup(self):
        c = self.cfg
        nsv = c["nsv"]
        # rough relation for grid ranges / starting values
        Mobs = self.m - (MU_FAC * np.log(self.cz) + 15.0)
        A = np.vstack([np.ones(self.N), self.w - 2.5]).T
        coef = np.linalg.lstsq(A, Mobs, rcond=None)[0]
        self.a0 = float(coef[0])
        self.b0 = float(min(coef[1] * 1.1, -2.0))
        res = Mobs - A @ coef
        self.s0 = float(np.clip(np.std(res) * 0.8, 0.15, 1.0))
        # eta grid
        heta = float(min(c["heta_max"], max(self.sw.min(), 0.004)))
        self.sw = np.maximum(self.sw, 0.8 * heta)
        eta_lo = float(np.min(self.w - c["nsig_eta"] * self.sw)) - heta
        eta_hi = float(np.max(self.w + c["nsig_eta"] * self.sw)) + heta
        eta_lo = min(eta_lo, 2.25)
        eta_hi = max(eta_hi, 2.75)
        J = int(math.ceil((eta_hi - eta_lo) / heta)) + 1
        self.heta, self.eta0, self.J = heta, eta_lo, J
        self.eta = eta_lo + heta * np.arange(J)
        self.eta_hi = float(self.eta[-1])
        self.x = self.eta - 2.5
        self.xt = self.x / c["xscale"]
        # r floor
        self.rfloor = max(self.czmin - nsv * self.sigv, 0.05 * self.czmin, 1.0)
        # M grid
        dM = float(min(c["dM_max"], max(self.sm.min(), 0.0125)))
        mu_floor = MU_FAC * math.log(self.rfloor) + 15.0
        M_hi = self.mlim - mu_floor + 6.0 * self.sm.max() + dM
        mu_top = MU_FAC * math.log(self.czmax + nsv * self.sigv) + 15.0
        M_lo = min(float(np.min(self.m)) - mu_top - 1.0,
                   self.a0 + self.b0 * (eta_hi - 2.5) - 2.5)
        L = int(math.ceil((M_hi - M_lo) / dM)) + 1
        self.dM, self.M0, self.L = dM, M_lo, L
        self.Mgrid = M_lo + dM * np.arange(L)
        # precompute kernels
        self.elo, self.ehi, self.eoff, self.evals = precompute_eta(self.w, self.sw, eta_lo, heta, J, c["nsig_eta"])
        self.klo, self.khi, self.koff, self.kvals = precompute_K(self.cz, self.m, self.sm, self.sigv,
                                                                 M_lo, dM, L, self.rfloor, nsv, c["ktrim"])
        s2min, s2max = self.sm.min() ** 2, self.sm.max() ** 2
        if s2max - s2min < 1e-12:
            s2max = s2min * 1.01 + 1e-8
        nsm = c["nsm"]
        s2n = np.linspace(s2min, s2max, nsm)
        self.smn = np.sqrt(s2n)
        self.Sn = precompute_S(self.smn, self.mlim, self.czmin, self.czmax, self.sigv, M_lo, dM, L,
                               self.rfloor, nsv)
        self.Sn /= self.Sn.max()
        tpos = (self.sm ** 2 - s2min) / (s2max - s2min) * (nsm - 1)
        ci = np.clip(np.floor(tpos).astype(np.int64), 0, nsm - 2)
        self.ci = ci
        self.ti = np.clip(tpos - ci, 0.0, 1.0)
        # scatter-shape spline
        self.zL = -c["zmax"]
        self.hz = c["hz"]
        self.nint = int(round(2 * c["zmax"] / c["hz"]))
        self.K = self.nint + 3
        self.zf = np.linspace(-c["zmax"], c["zmax"], int(round(2 * c["zmax"] / 0.04)) + 1)
        tk = self.zL + (np.arange(self.K) - 1) * self.hz
        self.alpha_gauss = -0.5 * (tk ** 2 - self.hz ** 2 / 3.0)
        # complement of {1, z, z^2} in coefficient space
        Pm = np.vstack([np.ones(self.K), tk, tk ** 2]).T
        U, _, _ = np.linalg.svd(Pm, full_matrices=True)
        self.Q = np.ascontiguousarray(U[:, 3:])
        self.Kq = self.K - 3
        # log s spline and log phi spline over eta grid
        hs = c["hs"]
        self.ns_int = max(int(math.ceil((self.eta_hi - eta_lo) / hs)), 2)
        self.Bs = bspline_design(self.eta, eta_lo, (self.eta_hi - eta_lo) / self.ns_int, self.ns_int)
        self.ns = self.ns_int + 3
        hphi = c["hphi"]
        self.np_int = max(int(math.ceil((self.eta_hi - eta_lo) / hphi)), 4)
        self.Bp = bspline_design(self.eta, eta_lo, (self.eta_hi - eta_lo) / self.np_int, self.np_int)
        self.npar_phi = self.np_int + 3
        # penalties
        D3 = diff_matrix(self.K, 3)
        self.P3 = self.Q.T @ (D3.T @ D3) @ self.Q
        D2s = diff_matrix(self.ns, 2)
        self.P2s = D2s.T @ D2s
        D3p = diff_matrix(self.npar_phi, 3)
        self.P3p = D3p.T @ D3p + np.ones((self.npar_phi, self.npar_phi)) / self.npar_phi ** 2
        hist = np.zeros(J)
        jj = np.clip(np.round((self.w - eta_lo) / heta).astype(int), 0, J - 1)
        np.add.at(hist, jj, 1.0)
        self.anchor_w = (hist + 1.0) / (hist + 1.0).sum()
        # parameter layout
        Kq, ns, npp = self.Kq, self.ns, self.npar_phi
        self.sl_g = slice(2, 2 + ns)
        self.sl_al = slice(2 + ns, 2 + ns + Kq)
        self.sl_be = slice(2 + ns + Kq, 2 + ns + 2 * Kq)
        self.sl_ph = slice(2 + ns + 2 * Kq, 2 + ns + 2 * Kq + npp)
        self.npar = 2 + ns + 2 * Kq + npp

    # ------------------------------------------------------------------
    def theta0(self):
        th = np.zeros(self.npar)
        th[0] = self.a0
        th[1] = self.b0
        th[self.sl_g] = math.log(self.s0)
        return th

    def unpack(self, th):
        return th[0], th[1], th[self.sl_g], th[self.sl_al], th[self.sl_be], th[self.sl_ph]

    def coefs(self, th):
        al = self.alpha_gauss + self.Q @ th[self.sl_al]
        be = self.Q @ th[self.sl_be]
        return al, be

    def _lik(self, G):
        args = (G, self.elo, self.ehi, self.eoff, self.evals, self.klo, self.khi, self.koff,
                self.kvals, self.Sn, self.ci, self.ti, self.wgt)
        if self.par_ok:
            try:
                return lik_core_par(*args, self.cfg["nthr"])
            except Exception:
                self.par_ok = False
        return lik_core_ser(*args, 1)

    def nll(self, th, want_grad=True):
        c = self.cfg
        self.nfev += 1
        a, b, gam, alq, beq, xi = self.unpack(th)
        al, be = self.coefs(th)
        logs_raw = self.Bs @ gam
        logs = np.clip(logs_raw, LOGS_MIN, LOGS_MAX)
        cm = al[None, :] + self.xt[:, None] * be[None, :]
        F, mu, sd, EB, CzB, CvB = forward(a, b, logs, cm, self.x, self.M0, self.dM, self.L,
                                          self.zL, self.hz, self.nint, self.zf)
        lphi = self.Bp @ xi
        lphi = lphi - lphi.max()
        phi = np.exp(lphi)
        G = F * phi[:, None]
        ll, dG = self._lik(G)
        pen = 0.5 * c["lam_alpha"] * alq @ self.P3 @ alq
        pen += 0.5 * c["lam_beta"] * beq @ self.P3 @ beq + 0.5 * c["ridge_beta"] * beq @ beq
        pen += 0.5 * c["lam_s"] * gam @ self.P2s @ gam
        pen += 0.5 * c["lam_phi"] * xi @ self.P3p @ xi
        lsd = np.log(sd)
        aw = self.anchor_w
        if c["kappa"] > 0:
            pen += 0.5 * c["kappa"] * np.sum(aw * (mu ** 2 + lsd ** 2))
        val = -ll + pen
        self.last_ll = ll
        if not want_grad:
            return val
        Gam = G * dG
        ga, gb, gls, glphi, gc = backward(Gam, a, b, logs, cm, self.x, self.M0, self.dM, self.L,
                                          self.zL, self.hz, self.nint, mu, sd, EB, CzB, CvB)
        gct = -gc
        if c["kappa"] > 0:
            gct = gct + c["kappa"] * aw[:, None] * (mu[:, None] * CzB + (lsd / (2.0 * sd ** 2))[:, None] * CvB)
        g = np.zeros(self.npar)
        g[0] = -ga
        g[1] = -gb
        gls = np.where((logs_raw > LOGS_MIN) & (logs_raw < LOGS_MAX), gls, 0.0)
        g[self.sl_g] = -(self.Bs.T @ gls) + c["lam_s"] * (self.P2s @ gam)
        g[self.sl_al] = self.Q.T @ gct.sum(axis=0) + c["lam_alpha"] * (self.P3 @ alq)
        g[self.sl_be] = self.Q.T @ (gct * self.xt[:, None]).sum(axis=0) + c["lam_beta"] * (self.P3 @ beq) \
            + c["ridge_beta"] * beq
        g[self.sl_ph] = -(self.Bp.T @ glphi) + c["lam_phi"] * (self.P3p @ xi)
        return val, g

    # ------------------------------------------------------------------
    def _lbfgs(self, th, free, maxit, T=None, ftol=1e-12, gtol=1e-7):
        idx = np.where(free)[0]
        base = th.copy()

        if T is None:
            def fg(p):
                t = base.copy()
                t[idx] = p
                v, g = self.nll(t)
                return v, g[idx]
            x0 = th[idx]
        else:
            def fg(y):
                t = base.copy()
                t[idx] = base[idx] + T @ y
                v, g = self.nll(t)
                return v, T.T @ g[idx]
            x0 = np.zeros(len(idx))
        r = minimize(fg, x0, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=maxit, maxfun=int(maxit * 1.25) + 5, ftol=ftol, gtol=gtol, maxcor=25))
        t = base.copy()
        if T is None:
            t[idx] = r.x
        else:
            t[idx] = base[idx] + T @ r.x
        return t, r

    def fd_hessian(self, th, free, h=1e-3):
        idx = np.where(free)[0]
        n = len(idx)
        H = np.zeros((n, n))
        _, g0 = self.nll(th)
        for k in range(n):
            tp = th.copy()
            tp[idx[k]] += h
            _, gp = self.nll(tp)
            H[k] = (gp[idx] - g0[idx]) / h
        return 0.5 * (H + H.T), g0[idx]

    @staticmethod
    def _precond(H):
        ev, V = np.linalg.eigh(H)
        floor = max(ev.max() * 1e-10, 1e-6)
        ev = np.maximum(np.abs(ev), floor)
        return V / np.sqrt(ev)[None, :]

    def fit(self, verbose=False, maxiter=(80, 300), th_init=None, time_budget=300.0, max_rep=4):
        """Penalised ML fit.  Stage 1: Gaussian scatter shape (plain L-BFGS).  Then repeat:
        finite-difference Hessian -> L-BFGS in Hessian-preconditioned coordinates, until the
        Newton decrement / achieved improvement is negligible."""
        t0 = time.time()
        deadline = t0 + time_budget
        th = self.theta0() if th_init is None else th_init.copy()
        free_all = np.ones(self.npar, bool)
        log = []

        def t_eval():
            return max((time.time() - t0) / max(self.nfev - nfev0, 1), 1e-3)

        def cap(maxit):
            left = deadline - time.time()
            return int(max(5, min(maxit, 0.75 * left / t_eval())))

        nfev0 = self.nfev
        if th_init is None:
            free = free_all.copy()
            free[self.sl_al] = False
            free[self.sl_be] = False
            th, r = self._lbfgs(th, free, maxiter[0], ftol=1e-9)
            log.append(("stage1", r.nit, float(r.fun), time.time() - t0))
        free = free_all.copy()
        if not self.cfg["tilt"]:
            free[self.sl_be] = False
        nfree = int(free.sum())
        fbest = float(self.nll(th, False))
        self.converged = False
        for rep in range(max_rep):
            if time.time() + (nfree + 20) * t_eval() > deadline:
                break
            H, g0 = self.fd_hessian(th, free)
            T = self._precond(H)
            dec = float(np.sum((T.T @ g0) ** 2))  # ~ 2 x expected improvement
            log.append(("hess%d" % rep, 0, dec, time.time() - t0))
            if rep > 0 and dec < 2e-3:
                self.converged = True
                break
            th_new, r = self._lbfgs(th, free, cap(maxiter[1]), T=T)
            log.append(("newton%d" % rep, r.nit, float(r.fun), time.time() - t0))
            improved = fbest - float(r.fun)
            if float(r.fun) <= fbest:
                th = th_new
                fbest = float(r.fun)
            if rep > 0 and improved < 1e-3:
                self.converged = True
                break
        self.theta = th
        self.fbest = fbest
        self.fitlog = log
        if verbose:
            for item in log:
                print(item, flush=True)
            print("nfev", self.nfev, "converged", self.converged, flush=True)
        return th

    # ------------------------------------------------------------------
    def scatter_density(self, th, eta, ngrid=4801):
        """Returns (eps grid, pdf, sd) of the scatter at a given eta."""
        gam = th[self.sl_g]
        al, be = self.coefs(th)
        Bs1 = bspline_design(np.array([eta]), self.eta0, (self.eta_hi - self.eta0) / self.ns_int, self.ns_int)
        s = float(np.exp(np.clip(Bs1 @ gam, LOGS_MIN, LOGS_MAX))[0])
        cj = al + be * ((eta - 2.5) / self.cfg["xscale"])
        z = np.linspace(self.zL, -self.zL, ngrid)
        Bz = bspline_design(z, self.zL, self.hz, self.nint)
        lq = Bz @ cj
        q = np.exp(lq - lq.max())
        q /= np.trapz(q, z)
        mu = np.trapz(q * z, z)
        sd = math.sqrt(np.trapz(q * (z - mu) ** 2, z))
        eps = s * (z - mu) / sd
        pdf = q * sd / s
        return eps, pdf, s

    def quantiles(self, th, eta, probs=(0.1, 0.9)):
        eps, pdf, s = self.scatter_density(th, eta)
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(eps))])
        cdf /= cdf[-1]
        return [float(np.interp(p, cdf, eps)) for p in probs]

    def result(self, th=None):
        th = self.theta if th is None else th
        return {
            "zero_point": float(th[0]),
            "slope": float(th[1]),
            "scatter_quantiles": [self.quantiles(th, 2.3), self.quantiles(th, 2.7)],
        }


def fallback_estimate(cz, mag, logw):
    Mobs = mag - (5.0 * np.log10(cz) + 15.0)
    A = np.vstack([np.ones(len(cz)), logw - 2.5]).T
    coef = np.linalg.lstsq(A, Mobs, rcond=None)[0]
    return {"zero_point": float(coef[0]), "slope": float(coef[1]),
            "scatter_quantiles": [[-0.5, 0.5], [-0.5, 0.5]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    import pandas as pd
    d = pd.read_csv(os.path.join(args.data_dir, "galaxies.csv"))
    with open(os.path.join(args.data_dir, "survey.json")) as fh:
        survey = json.load(fh)
    cz = d["cz"].to_numpy(float)
    mag = d["mag"].to_numpy(float)
    me = d["mag_err"].to_numpy(float)
    lw = d["logw"].to_numpy(float)
    le = d["logw_err"].to_numpy(float)
    out = fallback_estimate(cz, mag, lw)
    try:
        with open(args.output, "w") as fh:
            json.dump(out, fh)
    except Exception:
        pass
    try:
        model = TFModel(cz, mag, me, lw, le, survey)
        model.fit(verbose=args.verbose)
        res = model.result()
        ok = all(math.isfinite(v) for v in [res["zero_point"], res["slope"]] +
                 res["scatter_quantiles"][0] + res["scatter_quantiles"][1])
        if ok:
            out = res
    except Exception as exc:  # keep the fallback
        sys.stderr.write("fit failed: %r\n" % (exc,))
    with open(args.output, "w") as fh:
        json.dump(out, fh)
    if args.verbose:
        print(json.dumps(out), "time %.1f" % (time.time() - t0))


if __name__ == "__main__":
    main()

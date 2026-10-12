#!/usr/bin/env python3
"""Tully-Fisher calibration from a magnitude- and velocity-limited redshift survey.

Semi-parametric maximum (penalised) likelihood for the joint density of the
observables (cz, mag, logw) of the selected galaxies:

  p_i = L_i / Norm(sigma_m,i)

  L_i  = int d eta  phi(eta) N(logw_i | eta, sw_i)
         int d M    f(M - a - b (eta-2.5) | eta) K_i(M)
  K_i  = int d r r^2 N(cz_i | r, sigma_v) N(mag_i | M + mu(r), sm_i)
  Norm = int d eta phi(eta) int d M f(.|eta) V(M; sm)
  V    = int d r r^2 P(czmin <= cz <= czmax | r) P(mag <= maglim | M, r, sm)

phi (line-width function): exp(cubic B-spline), free.
f (scatter): mean-zero by construction, f(eps|eta) = h(eps/s(eta) ; eta)/s(eta),
   log s(eta) polynomial in eta, h a mixture of cubic B-spline bumps on a
   uniform grid with softmax weights whose logits are polynomial in eta
   (P-spline density with eta-dependent shape).
"""
import os
import sys

os.environ.setdefault("NUMBA_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
if "NUMBA_CACHE_DIR" not in os.environ:
    import tempfile
    os.environ["NUMBA_CACHE_DIR"] = os.path.join(tempfile.gettempdir(), "numba_cache_tf")

import argparse
import json
import math
import time

import numpy as np
from numba import njit, prange
from scipy.optimize import minimize
from scipy.special import ndtr

SQRT2PI = math.sqrt(2.0 * math.pi)

# ----------------------------------------------------------------------------
# global discretisation constants
# ----------------------------------------------------------------------------
ETA0 = 0.8          # start of eta lattice
DLAT = 0.005        # lattice spacing in eta
NLAT = 561          # lattice covers [0.8, 3.6]
XREF = 2.5
OMEGA_BG = 1e-6     # weight of broad safety component
SIG_BG = 3.0        # its sd in mag


# ----------------------------------------------------------------------------
# numba kernels
# ----------------------------------------------------------------------------
@njit(cache=False)
def _mu_kernel_nodes(cz, mag, sm, sigv, hcap, hfac, tailp, nsm, Mn_out, Mw_out, maxn):
    """Nodes/weights representing K_i(M) dM for one galaxy.  Returns count."""
    rlo = max(cz - 6.0 * sigv, 0.05 * cz)
    rlo = max(rlo, 1.0)
    rhi = cz + 6.0 * sigv
    ylo = 5.0 * math.log10(rlo) + 15.0
    yhi = 5.0 * math.log10(rhi) + 15.0
    sy_far = (5.0 / math.log(10.0)) * sigv / rhi
    stepy = 0.4 * min(sm, sy_far)
    ny = int((yhi - ylo) / stepy) + 2
    stepy = (yhi - ylo) / (ny - 1)
    py = np.empty(ny)
    tot = 0.0
    for j in range(ny):
        y = ylo + j * stepy
        r = 10.0 ** ((y - 15.0) / 5.0)
        z = (cz - r) / sigv
        v = r * r * r * math.exp(-0.5 * z * z)
        py[j] = v
        tot += v
    c = 0.0
    jlo = 0
    for j in range(ny):
        c += py[j]
        if c > tailp * tot:
            jlo = j
            break
    c = 0.0
    jhi = ny - 1
    for j in range(ny - 1, -1, -1):
        c += py[j]
        if c > tailp * tot:
            jhi = j
            break
    y_a = ylo + jlo * stepy
    y_b = ylo + jhi * stepy
    M_lo = mag - y_b - nsm * sm
    M_hi = mag - y_a + nsm * sm
    sy_loc = (5.0 / math.log(10.0)) * sigv / (cz + 4.0 * sigv)
    h = hfac * math.sqrt(sm * sm + sy_loc * sy_loc)
    if h > hcap:
        h = hcap
    nm = int((M_hi - M_lo) / h) + 2
    if nm > maxn:
        nm = maxn
    h = (M_hi - M_lo) / (nm - 1)
    norm = 1.0 / (SQRT2PI * sm)
    for q in range(nm):
        M = M_lo + q * h
        acc = 0.0
        for j in range(jlo, jhi + 1):
            y = ylo + j * stepy
            e = (mag - M - y) / sm
            if e > -7.0 and e < 7.0:
                acc += py[j] * math.exp(-0.5 * e * e)
        Mn_out[q] = M
        Mw_out[q] = acc * norm * stepy * h
    return nm


@njit(cache=False)
def build_nodes(cz, mag, sm, logw, sw, sigv, hcap, hfac, tailp, nsm, nsw, estep):
    n = cz.shape[0]
    maxn = 4000
    tmpM = np.empty(maxn)
    tmpW = np.empty(maxn)
    M_ptr = np.zeros(n + 1, np.int64)
    Mn_list = []
    Mw_list = []
    for i in range(n):
        nm = _mu_kernel_nodes(cz[i], mag[i], sm[i], sigv, hcap, hfac, tailp, nsm, tmpM, tmpW, maxn)
        t = 0.0
        for q in range(nm):
            t += tmpW[q]
        for q in range(nm):
            Mn_list.append(tmpM[q])
            Mw_list.append(tmpW[q] / t)
        M_ptr[i + 1] = M_ptr[i] + nm
    Mn = np.array(Mn_list)
    Mw = np.array(Mw_list)
    # eta nodes on the lattice
    e_first = np.zeros(n, np.int64)
    e_count = np.zeros(n, np.int64)
    e_stride = np.zeros(n, np.int64)
    e_ptr = np.zeros(n + 1, np.int64)
    ew_list = []
    for i in range(n):
        st = int(math.floor(1.1 * sw[i] / DLAT))
        if st > estep:
            st = estep
        if st < 1:
            st = 1
        lo = logw[i] - nsw * sw[i]
        hi = logw[i] + nsw * sw[i]
        p0 = int(math.ceil((lo - ETA0) / DLAT))
        if p0 < 0:
            p0 = 0
        p1 = int(math.floor((hi - ETA0) / DLAT))
        if p1 > NLAT - 1:
            p1 = NLAT - 1
        cnt = (p1 - p0) // st + 1
        if cnt < 1:
            cnt = 1
        t = 0.0
        ws = np.empty(cnt)
        for j in range(cnt):
            eta = ETA0 + (p0 + j * st) * DLAT
            z = (logw[i] - eta) / sw[i]
            ws[j] = math.exp(-0.5 * z * z)
            t += ws[j]
        for j in range(cnt):
            ew_list.append(ws[j] / t)
        e_first[i] = p0
        e_count[i] = cnt
        e_stride[i] = st
        e_ptr[i + 1] = e_ptr[i] + cnt
    ew = np.array(ew_list)
    return Mn, Mw, M_ptr, e_first, e_count, e_stride, ew, e_ptr


@njit(cache=False)
def bg_terms(Mn, Mw, M_ptr, e_first, e_count, e_stride, e_ptr, x_lat, a0, b0):
    """Broad safety component, evaluated once around a fixed reference line."""
    n = e_first.shape[0]
    out = np.zeros(e_ptr[n])
    cbg = 1.0 / (SQRT2PI * SIG_BG)
    for i in range(n):
        for j in range(e_count[i]):
            p = e_first[i] + j * e_stride[i]
            base = a0 + b0 * x_lat[p]
            acc = 0.0
            for q in range(M_ptr[i], M_ptr[i + 1]):
                e = (Mn[q] - base) / SIG_BG
                acc += Mw[q] * math.exp(-0.5 * e * e)
            out[e_ptr[i] + j] = acc * cbg
    return out


@njit(parallel=True, fastmath=True, cache=False)
def like_core(nch, ch_lo, ch_hi, mult,
              Mn, Mw, M_ptr, e_first, e_count, e_stride, ew, e_ptr, ebg,
              a, b, x_lat, s_lat, mt_lat, phi_lat, pi_pad, delta, K, Kc,
              want_grad, logL_out,
              G_ll, G_a, G_b, G_lphi, G_mt, G_ls, G_pi, maxe):
    """Sum_i mult_i log L_i with gradient pieces accumulated per chunk.
    pi_pad has K+6 columns (3 zero columns of padding on each side)."""
    inv_delta = 1.0 / delta
    KP = K + 6
    for c in prange(nch):
        T = np.zeros((maxe, KP))
        cA = np.empty(maxe)
        cB = np.empty(maxe)
        vA = np.empty(maxe)
        vD = np.empty(maxe)
        vE = np.empty(maxe)
        kmn = np.empty(maxe, np.int64)
        kmx = np.empty(maxe, np.int64)
        ll = 0.0
        ga = 0.0
        gb = 0.0
        for i in range(ch_lo[c], ch_hi[c]):
            ne = e_count[i]
            p0 = e_first[i]
            st = e_stride[i]
            ep = e_ptr[i]
            m0 = M_ptr[i]
            m1 = M_ptr[i + 1]
            L = 0.0
            for j in range(ne):
                p = p0 + j * st
                inv_s = 1.0 / s_lat[p]
                base = a + b * x_lat[p]
                mt = mt_lat[p]
                A = 0.0
                D = 0.0
                E = 0.0
                kmin = KP
                kmax = -1
                for q in range(m0, m1):
                    e = Mn[q] - base
                    tt = (e * inv_s + mt) * inv_delta + Kc
                    fl = math.floor(tt)
                    i0 = int(fl)
                    if i0 >= -2 and i0 <= K:
                        wq = Mw[q]
                        f = tt - fl
                        omf = 1.0 - f
                        f2 = f * f
                        f3 = f2 * f
                        b0 = omf * omf * omf * 0.16666666666666666
                        b1 = (3.0 * f3 - 6.0 * f2 + 4.0) * 0.16666666666666666
                        b2 = (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) * 0.16666666666666666
                        b3 = f3 * 0.16666666666666666
                        d0 = -0.5 * omf * omf
                        d1 = 0.5 * (3.0 * f2 - 4.0 * f)
                        d2 = 0.5 * (-3.0 * f2 + 2.0 * f + 1.0)
                        d3 = 0.5 * f2
                        kk = i0 + 2
                        p_0 = pi_pad[p, kk]
                        p_1 = pi_pad[p, kk + 1]
                        p_2 = pi_pad[p, kk + 2]
                        p_3 = pi_pad[p, kk + 3]
                        H = p_0 * b0 + p_1 * b1 + p_2 * b2 + p_3 * b3
                        Hp = p_0 * d0 + p_1 * d1 + p_2 * d2 + p_3 * d3
                        if want_grad:
                            T[j, kk] += wq * b0
                            T[j, kk + 1] += wq * b1
                            T[j, kk + 2] += wq * b2
                            T[j, kk + 3] += wq * b3
                            if kk < kmin:
                                kmin = kk
                            if kk + 3 > kmax:
                                kmax = kk + 3
                        A += wq * H
                        D += wq * Hp
                        E += wq * Hp * e
                kmn[j] = kmin
                kmx[j] = kmax
                wphi = ew[ep + j] * phi_lat[p]
                cA[j] = wphi * (1.0 - OMEGA_BG) * inv_delta * inv_s
                cB[j] = wphi * OMEGA_BG * ebg[ep + j]
                vA[j] = A
                vD[j] = D
                vE[j] = E * inv_s
                L += cA[j] * A + cB[j]
            if L < 1e-300:
                L = 1e-300
            lg = math.log(L)
            logL_out[i] = lg
            ll += mult[i] * lg
            if want_grad:
                fac = mult[i] / L
                for j in range(ne):
                    p = p0 + j * st
                    inv_s = 1.0 / s_lat[p]
                    ca = cA[j] * fac
                    G_lphi[c, p] += ca * vA[j] + cB[j] * fac
                    dm = ca * vD[j] * inv_delta
                    G_mt[c, p] += dm
                    da = -dm * inv_s
                    ga += da
                    gb += da * x_lat[p]
                    G_ls[c, p] += -ca * vA[j] - ca * inv_delta * vE[j]
                    for k in range(kmn[j], kmx[j] + 1):
                        G_pi[c, p, k] += ca * T[j, k]
                        T[j, k] = 0.0
        G_ll[c] = ll
        G_a[c] = ga
        G_b[c] = gb


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def bspline_basis_matrix(x, t0, dt, ncoef):
    """Cubic uniform B-spline basis (ncoef functions, centre of k-th at t0+k*dt)."""
    tt = (np.asarray(x) - t0) / dt
    Bm = np.zeros((len(tt), ncoef))
    i0 = np.floor(tt).astype(int)
    f = tt - i0
    vals = [(1 - f) ** 3 / 6.0,
            (3 * f ** 3 - 6 * f ** 2 + 4) / 6.0,
            (-3 * f ** 3 + 3 * f ** 2 + 3 * f + 1) / 6.0,
            f ** 3 / 6.0]
    rows = np.arange(len(tt))
    for r in range(4):
        k = i0 - 1 + r
        ok = (k >= 0) & (k < ncoef)
        Bm[rows[ok], k[ok]] = vals[r][ok]
    return Bm


def diff_matrix(n, order):
    D = np.eye(n)
    for _ in range(order):
        D = np.diff(D, axis=0)
    return D


def selection_volume(Mgrid, sm_values, mlim, czmin, czmax, sigv):
    """V(M; sm) on Mgrid for each sm in sm_values (arbitrary overall units)."""
    rlo = max(czmin - 7.0 * sigv, 1.0)
    rhi = czmax + 7.0 * sigv
    ylo = 5 * np.log10(rlo) + 15
    yhi = 5 * np.log10(rhi) + 15
    ny = int((yhi - ylo) / 0.004) + 2
    y = np.linspace(ylo, yhi, ny)
    dy = y[1] - y[0]
    r = 10 ** ((y - 15) / 5)
    pc = ndtr((czmax - r) / sigv) - ndtr((czmin - r) / sigv)
    wy = r ** 3 * pc * dy
    wy /= wy.sum()
    out = np.empty((len(sm_values), len(Mgrid)))
    for j, sm in enumerate(sm_values):
        for s0 in range(0, len(Mgrid), 64):
            Mg = Mgrid[s0:s0 + 64]
            out[j, s0:s0 + 64] = (ndtr((mlim - Mg[:, None] - y[None, :]) / sm) * wy[None, :]).sum(1)
    return out


def initial_guess(cz, mag, logw, sw):
    """Crude a, b: inverse regression (logw on M) for galaxies with decent distances."""
    M = mag - 5 * np.log10(cz) - 15
    sel = cz > 3000
    if sel.sum() < 200:
        sel = np.ones(len(cz), bool)
    x = logw[sel] - XREF
    y = M[sel]
    c1, c0 = np.polyfit(y, x, 1)
    b = 1.0 / c1
    a = -c0 / c1
    if not np.isfinite(b) or b > -2 or b < -20:
        b = -7.0
        a = np.median(y - b * x)
    res = y - (a + b * x)
    sd = 1.4826 * np.median(np.abs(res - np.median(res)))
    return float(a), float(b), float(sd)


class Geometry:
    """Quantities fixed by the full data set (shared by sub-sample models)."""

    def __init__(self, cz, mag, sm, logw, sw, mlim, czmin, czmax, sigv, K=41, dz=0.3,
                 Js=2, Jb=1, nsmcls=2, hM=0.03, dphi=0.1):
        self.K = K
        self.dz = dz
        self.Js = Js
        self.Jb = Jb
        self.mlim, self.czmin, self.czmax, self.sigv = mlim, czmin, czmax, sigv
        self.n_full = len(cz)
        lat = ETA0 + DLAT * np.arange(NLAT)
        self.lat = lat
        self.x_lat = lat - XREF
        wlo, whi, swmax = logw.min(), logw.max(), sw.max()
        self.eta_lo = max(wlo - 4.6 * swmax - 0.25, ETA0 + 0.05)
        self.eta_hi = min(whi + 4.6 * swmax + 0.25, lat[-1] - 0.05)
        # sigma_m classes for the normalisation
        t = sm ** 2
        edges = np.quantile(t, np.linspace(0, 1, nsmcls + 1))
        edges[-1] += 1e-12
        cls = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, nsmcls - 1)
        if t.max() - t.min() < 1e-12:
            cls[:] = 0
        self.cls = cls
        self.sm_cls = []
        self.cls_ids = []
        for j in range(nsmcls):
            sel = cls == j
            if sel.sum() == 0:
                continue
            self.sm_cls.append(math.sqrt(t[sel].mean()))
            self.cls_ids.append(j)
        r_tiny = max(czmin - 7.0 * sigv, 1.0)
        M_faint = mlim - (5 * math.log10(r_tiny) + 15) + 0.6
        Mg = np.arange(-30.0, M_faint + hM, hM)
        V = selection_volume(Mg, self.sm_cls, mlim, czmin, czmax, sigv)
        keep = V.max(0) > 1e-13
        last = len(keep) - 1 - int(np.argmax(keep[::-1]))
        self.Mg = Mg[:last + 1]
        self.V = V[:, :last + 1]
        q_lo, q_hi = np.quantile(logw, [0.005, 0.999])
        self.xc_lo = q_lo - XREF
        self.xc_hi = q_hi - XREF
        self.dphi = dphi
        self.t0phi = self.eta_lo - dphi
        self.nphi = int(math.ceil((self.eta_hi + dphi - self.t0phi) / dphi)) + 1
        self.a0, self.b0, self.sd0 = initial_guess(cz, mag, logw, sw)


class TFModel:
    def __init__(self, geom, cz, mag, sm, logw, sw, cls, nchunk=8, hcap=0.08, hfac=1.25,
                 tailp=1e-5, nsm=4.0, nsw=4.0, estep=2, norm_stride=2, verbose=False):
        g = geom
        self.g = g
        self.verbose = verbose
        self.n = len(cz)
        K = g.K
        self.K = K
        self.Kc = (K - 1) / 2.0
        self.dz = g.dz
        self.ck = (np.arange(K) - self.Kc) * g.dz
        self.Js = g.Js
        self.Jb = g.Jb
        self.x_lat = g.x_lat
        t0 = time.time()
        (Mn, Mw, M_ptr, e_first, e_count, e_stride, ew, e_ptr) = build_nodes(
            cz.astype(np.float64), mag.astype(np.float64), sm.astype(np.float64),
            logw.astype(np.float64), sw.astype(np.float64), float(g.sigv), float(hcap),
            float(hfac), float(tailp), float(nsm), float(nsw), int(estep))
        # ---- pseudo galaxies for the normalisation
        p_lo = int(math.ceil((g.eta_lo - ETA0) / DLAT))
        p_hi = int(math.floor((g.eta_hi - ETA0) / DLAT))
        ncnt = (p_hi - p_lo) // norm_stride + 1
        nps = len(g.sm_cls)
        n_cls = [float(np.sum(cls == j)) for j in g.cls_ids]
        Mn2 = np.concatenate([Mn] + [g.Mg] * nps)
        Mw2 = np.concatenate([Mw] + [g.V[j] / g.V[j].sum() for j in range(nps)])
        M_ptr2 = np.concatenate([M_ptr, M_ptr[-1] + len(g.Mg) * np.arange(1, nps + 1)])
        e_first2 = np.concatenate([e_first, np.full(nps, p_lo, np.int64)])
        e_count2 = np.concatenate([e_count, np.full(nps, ncnt, np.int64)])
        e_stride2 = np.concatenate([e_stride, np.full(nps, norm_stride, np.int64)])
        ew2 = np.concatenate([ew] + [np.full(ncnt, 1.0 / ncnt)] * nps)
        e_ptr2 = np.concatenate([e_ptr, e_ptr[-1] + ncnt * np.arange(1, nps + 1)])
        self.mult = np.concatenate([np.ones(self.n), -np.array(n_cls, float)])
        nodes = [Mn2, Mw2, M_ptr2.astype(np.int64), e_first2.astype(np.int64),
                 e_count2.astype(np.int64), e_stride2.astype(np.int64), ew2,
                 e_ptr2.astype(np.int64)]
        ebg = bg_terms(nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[7],
                       g.x_lat, float(g.a0), float(g.b0))
        nodes.append(ebg)
        self.nodes = tuple(nodes)
        self.ntot = self.n + nps
        self.maxe = int(e_count2.max()) + 1
        self.npairs = float(np.sum(np.diff(M_ptr2) * e_count2))
        if verbose:
            print("  model n=%d built %.1fs: M nodes/gal %.1f eta nodes/gal %.1f pairs %.2fM (norm %.2fM)" % (
                self.n, time.time() - t0, len(Mn) / self.n, len(ew) / self.n, self.npairs / 1e6,
                nps * ncnt * len(g.Mg) / 1e6), flush=True)
        nchunk = max(1, min(nchunk, self.n))
        bounds = np.linspace(0, self.n, nchunk + 1).astype(np.int64)
        lo = list(bounds[:-1]) + [self.n + j for j in range(nps)]
        hi = list(bounds[1:]) + [self.n + j + 1 for j in range(nps)]
        self.ch_lo = np.array(lo, np.int64)
        self.ch_hi = np.array(hi, np.int64)
        self.nch = len(lo)
        xc = np.clip(g.x_lat, g.xc_lo, g.xc_hi)
        self.psi = np.stack([xc ** (j + 1) for j in range(max(self.Js, self.Jb, 1))], axis=1)
        self.nphi = g.nphi
        self.Bphi = bspline_basis_matrix(g.lat, g.t0phi, g.dphi, g.nphi)
        self.D3a = diff_matrix(K, 3)
        self.D2b = diff_matrix(K, 2)
        self.D2phi = diff_matrix(self.nphi, 2)
        # penalties (scaled by the fraction of the data used)
        self.pscale = self.n / float(g.n_full)
        self.lam_alpha = 1.0
        self.lam_beta = 2.0
        self.ridge_beta = 0.02
        self.lam_phi = 0.05
        self.ridge_kappa2 = 1.0
        Js, Jb = self.Js, self.Jb
        self.i_a = 0
        self.i_b = 1
        self.i_k = slice(2, 3 + Js)
        self.i_al = slice(3 + Js, 3 + Js + K)
        self.i_be = slice(3 + Js + K, 3 + Js + K + Jb * K)
        self.i_ga = slice(3 + Js + K + Jb * K, 3 + Js + K + Jb * K + self.nphi)
        self.npar = 3 + Js + K + Jb * K + self.nphi
        sc = np.ones(self.npar)
        sc[0] = 0.02
        sc[1] = 0.1
        sc[2] = 0.03
        for j in range(Js):
            sc[3 + j] = 0.2 * 5.0 ** j
        sc[self.i_al] = 0.3
        for j in range(Jb):
            sc[3 + Js + K + j * K: 3 + Js + K + (j + 1) * K] = 2.0 * 5.0 ** j
        sc[self.i_ga] = 0.3
        self.scale = sc
        self.logL = np.zeros(self.ntot)
        self.nfev = 0

    # ------------------------------------------------------------------
    def unpack(self, th):
        a = th[self.i_a]
        b = th[self.i_b]
        kap = th[self.i_k]
        al = th[self.i_al]
        be = th[self.i_be].reshape(self.Jb, self.K)
        ga = th[self.i_ga]
        return a, b, kap, al, be, ga

    def lattice_quantities(self, th):
        a, b, kap, al, be, ga = self.unpack(th)
        ls = kap[0] + self.psi[:, :self.Js] @ kap[1:]
        s = np.exp(ls)
        lg = al[None, :] + self.psi[:, :self.Jb] @ be
        lg = lg - lg.max(1, keepdims=True)
        pi = np.exp(lg)
        pi /= pi.sum(1, keepdims=True)
        mt = pi @ self.ck
        lphi = self.Bphi @ ga
        lphi = lphi - lphi.max()
        phi = np.exp(lphi)
        return s, pi, mt, phi

    def objective(self, th, want_grad=True):
        a, b, kap, al, be, ga = self.unpack(th)
        s, pi, mt, phi = self.lattice_quantities(th)
        nch = self.nch
        K = self.K
        pi_pad = np.zeros((NLAT, K + 6))
        pi_pad[:, 3:K + 3] = pi
        G_ll = np.zeros(nch)
        G_a = np.zeros(nch)
        G_b = np.zeros(nch)
        G_lphi = np.zeros((nch, NLAT))
        G_mt = np.zeros((nch, NLAT))
        G_ls = np.zeros((nch, NLAT))
        G_pi = np.zeros((nch, NLAT, K + 6))
        like_core(nch, self.ch_lo, self.ch_hi, self.mult, *self.nodes,
                  float(a), float(b), self.x_lat, s, mt, phi, pi_pad, self.dz, K, self.Kc,
                  want_grad, self.logL, G_ll, G_a, G_b, G_lphi, G_mt, G_ls, G_pi, self.maxe)
        self.nfev += 1
        ll = G_ll.sum()
        ps = self.pscale
        pa = self.D3a @ al
        pen = ps * self.lam_alpha * (pa @ pa)
        pb = be @ self.D2b.T
        pen += ps * (self.lam_beta * np.sum(pb * pb) + self.ridge_beta * np.sum(be * be))
        pp = self.D2phi @ ga
        pen += ps * self.lam_phi * (pp @ pp)
        if self.Js >= 2:
            pen += ps * self.ridge_kappa2 * np.sum(kap[2:] ** 2)
        f = -ll + pen
        if not want_grad:
            return f
        g = np.zeros(self.npar)
        g[self.i_a] = G_a.sum()
        g[self.i_b] = G_b.sum()
        gls = G_ls.sum(0)
        gk = np.empty(self.Js + 1)
        gk[0] = gls.sum()
        gk[1:] = self.psi[:, :self.Js].T @ gls
        g[self.i_k] = gk
        gpi = G_pi.sum(0)[:, 3:K + 3]
        gmt = G_mt.sum(0)
        Q = gpi + gmt[:, None] * self.ck[None, :]
        dl = pi * (Q - (pi * Q).sum(1, keepdims=True))
        g[self.i_al] = dl.sum(0)
        g[self.i_be] = (self.psi[:, :self.Jb].T @ dl).ravel()
        g[self.i_ga] = self.Bphi.T @ G_lphi.sum(0)
        g = -g
        g[self.i_al] += ps * 2 * self.lam_alpha * (self.D3a.T @ pa)
        g[self.i_be] += ps * (2 * self.lam_beta * (pb @ self.D2b) + 2 * self.ridge_beta * be).ravel()
        g[self.i_ga] += ps * 2 * self.lam_phi * (self.D2phi.T @ pp)
        if self.Js >= 2:
            gk2 = np.zeros(self.Js + 1)
            gk2[2:] = ps * 2 * self.ridge_kappa2 * kap[2:]
            g[self.i_k] += gk2
        return f, g

    # ------------------------------------------------------------------
    def fit(self, th0, free=None, maxiter=500, tol=0.02, window=15, deadline=None, label=""):
        """L-BFGS on scaled parameters; stops when the objective improved by less than
        `tol` (log-likelihood units) over the last `window` iterations."""
        if free is None:
            free = np.ones(self.npar, bool)
        idx = np.where(free)[0]
        sc = self.scale[idx]
        th = th0.copy()
        hist = []
        state = {"best": (np.inf, th0[idx].copy())}

        class _Stop(Exception):
            pass

        def fun(z):
            th[idx] = z * sc
            f, g = self.objective(th, True)
            if f < state["best"][0]:
                state["best"] = (f, th[idx].copy())
            return f, g[idx] * sc

        def cb(z):
            hist.append(state["best"][0])
            if len(hist) > window and hist[-1 - window] - hist[-1] < tol:
                raise _Stop()
            if deadline is not None and time.time() > deadline:
                raise _Stop()

        msg = "converged"
        try:
            res = minimize(fun, th[idx] / sc, jac=True, method="L-BFGS-B", callback=cb,
                           options=dict(maxiter=maxiter, ftol=1e-15, gtol=1e-12, maxcor=30,
                                        maxls=30))
            msg = str(res.message)
        except _Stop:
            msg = "stopped by criterion"
        th[idx] = state["best"][1]
        if self.verbose:
            a, b, kap, al, be, ga = self.unpack(th)
            print("  %s f=%.4f nit=%d nfev=%d a=%.4f b=%.4f kap=%s %s" % (
                label, state["best"][0], len(hist), self.nfev, a, b, np.round(kap, 4), msg),
                flush=True)
        return th, state["best"][0]

    # ------------------------------------------------------------------
    def scatter_cdf(self, th, eta, ngrid=20001):
        a, b, kap, al, be, ga = self.unpack(th)
        xc = min(max(eta - XREF, self.g.xc_lo), self.g.xc_hi)
        psi = np.array([xc ** (j + 1) for j in range(max(self.Js, self.Jb, 1))])
        s = math.exp(kap[0] + psi[:self.Js] @ kap[1:])
        lg = al + psi[:self.Jb] @ be
        lg = lg - lg.max()
        pi = np.exp(lg)
        pi /= pi.sum()
        mt = pi @ self.ck
        u = np.linspace(self.ck[0] - 2 * self.dz, self.ck[-1] + 2 * self.dz, ngrid)
        Bm = bspline_basis_matrix(u, self.ck[0], self.dz, self.K)
        dens = Bm @ pi / self.dz
        cdf = np.cumsum(dens)
        cdf = cdf - 0.5 * dens
        cdf /= np.sum(dens)
        eps = s * (u - mt)
        return eps, cdf, dens / s

    def scatter_quantiles(self, th, eta, qs=(0.1, 0.9)):
        eps, cdf, _ = self.scatter_cdf(th, eta)
        return [float(np.interp(q, cdf, eps)) for q in qs]

    def scatter_moments(self, th, eta):
        eps, cdf, dens = self.scatter_cdf(th, eta)
        w = dens / dens.sum()
        m = np.sum(w * eps)
        v = np.sum(w * (eps - m) ** 2)
        sk = np.sum(w * (eps - m) ** 3) / v ** 1.5
        ku = np.sum(w * (eps - m) ** 4) / v ** 2 - 3
        return m, math.sqrt(v), sk, ku


DEFAULTS = dict(K=41, dz=0.3, Js=2, Jb=1, n_sub=7000,
                coarse=dict(estep=3, hfac=1.5, hcap=0.10),
                fine=dict(estep=2, hfac=1.25, hcap=0.08),
                pen=None, time_budget=400.0)


def run_fit(cz, mag, sm, logw, sw, mlim, czmin, czmax, sigv, verbose=False, **kw):
    cfg = dict(DEFAULTS)
    cfg.update(kw)
    tstart = time.time()
    deadline = tstart + cfg["time_budget"]
    geom = Geometry(cz, mag, sm, logw, sw, mlim, czmin, czmax, sigv, K=cfg["K"], dz=cfg["dz"],
                    Js=cfg["Js"], Jb=cfg["Jb"])
    n = len(cz)
    Js = cfg["Js"]

    def make(idx, node_kw):
        m = TFModel(geom, cz[idx], mag[idx], sm[idx], logw[idx], sw[idx], geom.cls[idx],
                    verbose=verbose, **node_kw)
        if cfg["pen"]:
            for k, v in cfg["pen"].items():
                setattr(m, k, v)
        return m

    rng = np.random.default_rng(12345)
    if n > cfg["n_sub"] * 1.5:
        idx_sub = np.sort(rng.choice(n, cfg["n_sub"], replace=False))
    else:
        idx_sub = np.arange(n)
    mA = make(idx_sub, cfg["coarse"])
    th = np.zeros(mA.npar)
    th[mA.i_a] = geom.a0
    th[mA.i_b] = geom.b0
    kap = np.zeros(Js + 1)
    kap[0] = math.log(min(max(geom.sd0 * 0.85, 0.1), 1.5))
    th[mA.i_k] = kap
    th[mA.i_al] = -0.5 * mA.ck ** 2
    mu_w = logw.mean()
    sd_w = max(logw.std(), 0.05)
    cen = geom.t0phi + geom.dphi * np.arange(geom.nphi)
    th[mA.i_ga] = -0.5 * ((cen - mu_w) / sd_w) ** 2
    # ---- stage 1: Gaussian scatter with log-linear scale (sub-sample, coarse nodes)
    free = np.zeros(mA.npar, bool)
    free[[0, 1, 2, 3]] = True
    free[mA.i_ga] = True
    th, _ = mA.fit(th, free, maxiter=400, tol=0.02, deadline=deadline, label="stage1")
    th_gauss = th.copy()
    # ---- stage 2: flexible scatter (kappa0 fixed: degenerate with the alpha profile)
    free = np.ones(mA.npar, bool)
    free[2] = False
    th, _ = mA.fit(th, free, maxiter=600, tol=0.02, deadline=deadline, label="stage2")
    if verbose:
        print("  t=%.1fs" % (time.time() - tstart), flush=True)
    # ---- stage 3: all galaxies, fine nodes
    model = mA
    if len(idx_sub) < n or cfg["fine"] != cfg["coarse"]:
        mB = make(np.arange(n), cfg["fine"])
        th, _ = mB.fit(th, free, maxiter=400, tol=0.02, deadline=deadline, label="stage3")
        model = mB
    if verbose:
        print("  t=%.1fs" % (time.time() - tstart), flush=True)
    return model, th, th_gauss


def results_from(model, th):
    a, b, kap, al, be, ga = model.unpack(th)
    qs = [model.scatter_quantiles(th, e) for e in (2.35, 2.55, 2.75)]
    return {"zero_point": float(a), "slope": float(b), "scatter_quantiles": qs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    import pandas as pd
    d = pd.read_csv(os.path.join(args.data_dir, "galaxies.csv"))
    with open(os.path.join(args.data_dir, "survey.json")) as fh:
        sv = json.load(fh)
    cz = d["cz"].to_numpy(float)
    mag = d["mag"].to_numpy(float)
    sm = d["mag_err"].to_numpy(float)
    logw = d["logw"].to_numpy(float)
    sw = d["logw_err"].to_numpy(float)
    model, th, thg = run_fit(cz, mag, sm, logw, sw, float(sv["mag_limit"]), float(sv["cz_min"]),
                             float(sv["cz_max"]), float(sv["sigma_v"]), verbose=args.verbose)
    out = results_from(model, th)
    if args.verbose:
        print(json.dumps(out, indent=1))
    with open(args.output, "w") as fh:
        json.dump(out, fh)


if __name__ == "__main__":
    main()

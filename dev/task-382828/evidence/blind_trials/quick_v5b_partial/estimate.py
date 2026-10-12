#!/usr/bin/env python3
"""Tully-Fisher calibration by semi-nonparametric maximum likelihood.

Likelihood of each galaxy: p(mag, logw | cz, mag <= mag_limit), which accounts
for the magnitude limit, the r^2 volume prior combined with the peculiar
velocity kernel (homogeneous Malmquist bias) and both measurement errors.

Stage 1: the population density h(eta, M) is a free 2-D histogram (NPMLE via
         EM for truncated data); gives a rough line a0, b0.
Stage 2: h(eta, M) = phi(eta) * sum_k lam_k(eta) g_k(M - a0 - b0 (eta - 2.5)),
         phi a free histogram (line-width function), g_k free histograms
         (scatter distribution at knot k), lam_k hat functions in eta.
         a, b follow from the knot means, the quantiles from g_k.
"""
import os
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import argparse, json, sys, time
import numpy as np
from scipy.special import ndtr
import math
from numba import njit, prange
import numba

ETA_REF = 2.5
ETA_Q = (2.35, 2.55, 2.75)


def build_A(x, le, eta_edges):
    A = (ndtr((eta_edges[None, 1:] - x[:, None]) / le[:, None])
         - ndtr((eta_edges[None, :-1] - x[:, None]) / le[:, None]))
    A[A < 1e-9] = 0.0
    return band(A)


def band(A):
    """Banded storage: start index, length, values (N x W)."""
    nz = A > 0
    N, I = A.shape
    start = np.argmax(nz, axis=1)
    end = I - np.argmax(nz[:, ::-1], axis=1)
    none = ~nz.any(axis=1)
    start[none] = 0; end[none] = 1
    ln = (end - start).astype(np.int64)
    W = int(ln.max())
    idx = np.minimum(start[:, None] + np.arange(W)[None, :], I - 1)
    V = np.take_along_axis(A, idx, axis=1)
    V[np.arange(W)[None, :] >= ln[:, None]] = 0.0
    return start.astype(np.int64), ln, np.ascontiguousarray(V)


@njit(parallel=True, cache=False)
def _build_BS(cz, mag, me, mlim, sv, M_edges, R, tmax):
    N = cz.shape[0]
    J = M_edges.shape[0] - 1
    dM = M_edges[1] - M_edges[0]
    B = np.zeros((N, J)); S = np.zeros((N, J))
    isq2 = 1.0 / math.sqrt(2.0)
    for n in prange(N):
        Be = np.zeros(J + 1)
        wsum = 0.0
        ime = 1.0 / me[n]
        for k in range(R):
            t = -tmax + 2.0 * tmax * k / (R - 1)
            r = cz[n] + sv * t
            if r <= 1.0:
                continue
            w = r * r * math.exp(-0.5 * t * t)
            wsum += w
            mu = 5.0 * math.log10(r) + 15.0
            for j in range(J + 1):
                z = (mag[n] - mu - M_edges[j]) * ime
                if z > 8.0:
                    Be[j] += w
                elif z > -8.0:
                    Be[j] += w * 0.5 * math.erfc(-z * isq2)
            for j in range(J):
                z = (mlim - mu - 0.5 * (M_edges[j] + M_edges[j + 1])) * ime
                if z > 8.0:
                    S[n, j] += w
                elif z > -8.0:
                    S[n, j] += w * 0.5 * math.erfc(-z * isq2)
        for j in range(J):
            v = (Be[j] - Be[j + 1]) / (wsum * dM)
            B[n, j] = v if v > 0.0 else 0.0
            S[n, j] /= wsum
    return B, S


def build_BS(cz, mag, me, mlim, sv, M_edges, R=41, tmax=5.0):
    B, S = _build_BS(cz, mag, me, float(mlim), float(sv), M_edges, R, tmax)
    B[B < 1e-9 * B.max(axis=1, keepdims=True)] = 0.0
    return band(B), S


@njit(cache=False)
def _GD(H, a0, al, av, b0, bl, bv, S):
    N = av.shape[0]
    I, J = H.shape
    G = np.zeros((I, J))
    hs = np.zeros(J)
    for i in range(I):
        for j in range(J):
            hs[j] += H[i, j]
    D = np.zeros(J)
    tot = 0.0
    ll = 0.0
    for n in range(N):
        ia = a0[n]; la = al[n]; jb = b0[n]; lb = bl[n]
        num = 0.0
        for p in range(la):
            acc = 0.0
            for q in range(lb):
                acc += H[ia + p, jb + q] * bv[n, q]
            num += av[n, p] * acc
        den = 0.0
        for j in range(J):
            den += S[n, j] * hs[j]
        if num <= 0.0 or den <= 0.0:
            continue
        inum = 1.0 / num
        for p in range(la):
            c = av[n, p] * inum
            for q in range(lb):
                G[ia + p, jb + q] += c * bv[n, q]
        iden = 1.0 / den
        for j in range(J):
            D[j] += S[n, j] * iden
        tot += iden
        ll += math.log(num * iden)
    return G, D, tot, ll


def GD(H, A, B, S):
    """log-likelihood and the sufficient matrices G_ij, D_j."""
    return _GD(H, A[0], A[1], A[2], B[0], B[1], B[2], S)


# ---------------------------------------------------------------- stage 1
def stage1(A, B, S, I, J, n_iter=60):
    H = np.full((I, J), 1.0 / (I * J))
    for it in range(n_iter):
        G, D, tot, ll = GD(H, A, B, S)
        H = H * G / np.maximum(D[None, :], 1e-300)
        H /= H.sum()
    return H


def line_from_H(H, A, B, S, eta_c, Mc):
    G, D, tot, ll = GD(H, A, B, S)
    Neff = (H * G).sum(1)
    phi = H.sum(1)
    mean = (H @ Mc) / np.maximum(phi, 1e-300)
    W = np.where(Neff > 20, Neff, 0.0)
    X = np.vstack([np.ones_like(eta_c), eta_c - ETA_REF]).T
    sw = np.sqrt(W)
    return np.linalg.lstsq(X * sw[:, None], mean * sw, rcond=None)[0]


# ---------------------------------------------------------------- stage 2
class Stage2:
    def __init__(self, A, B, S, idx, valid, lam, Kmat):
        self.Kmat = Kmat
        self.A, self.B, self.S = A, B, S
        self.idx, self.valid, self.lam = idx, valid, lam
        self.I, self.L = idx.shape
        self.K = lam.shape[1]; self.J = S.shape[1]
        self.ii = np.repeat(np.arange(self.I), self.L).reshape(self.I, self.L)

    def H_of(self, phi, g):
        F = self.lam @ g                      # I x L conditional distribution of eps
        H = np.zeros((self.I, self.J))
        PF = phi[:, None] * F
        H[self.ii[self.valid], self.idx[self.valid]] = PF[self.valid]
        return H, F

    def step(self, phi, c):
        g = c @ self.Kmat
        H, F = self.H_of(phi, g)
        G, D, tot, ll = GD(H, self.A, self.B, self.S)
        v = self.valid
        # expected complete-data count factor per cell: observed + never-selected
        Cfac = np.full((self.I, self.L), tot)          # cells off the M grid are never selected
        Cfac[v] = G[self.ii[v], self.idx[v]] + tot - D[self.idx[v]]
        Cil = phi[:, None] * Cfac
        phi_new = (Cil * F).sum(1)
        g_new = c * ((self.lam.T @ Cil) @ self.Kmat.T)
        phi_new /= phi_new.sum()
        g_new /= g_new.sum(1, keepdims=True)
        return phi_new, g_new, ll, (H * G).sum(1)

    def run(self, phi, g, max_iter=300, tol=2e-4, deadline=None, verbose=False, smooth=0.0):
        ll_old = -np.inf
        obs = None
        for it in range(max_iter):
            phi, g, ll, obs = self.step(phi, g)
            if smooth > 0:
                gs = g.copy()
                gs[:, 1:-1] = (1 - 2 * smooth) * g[:, 1:-1] + smooth * (g[:, :-2] + g[:, 2:])
                g = gs / gs.sum(1, keepdims=True)
            if verbose and it % 20 == 0:
                print('s2', it, ll, time.time(), file=sys.stderr)
            if it > 30 and abs(ll - ll_old) < tol:
                break
            ll_old = ll
            if deadline is not None and time.time() > deadline:
                break
        return phi, g @ self.Kmat, obs


def wquant(edges, p, q):
    c = np.concatenate([[0.0], np.cumsum(p)])
    c /= c[-1]
    return np.interp(q, c, edges)


def knot_weights(e, knots):
    K = len(knots)
    l = np.zeros(K)
    if e <= knots[0]:
        l[0] = 1
    elif e >= knots[-1]:
        l[-1] = 1
    else:
        k = int(np.searchsorted(knots, e)) - 1
        f = (e - knots[k]) / (knots[k + 1] - knots[k])
        l[k] = 1 - f; l[k + 1] = f
    return l


def pw_matrix(x, knots):
    """Rows: piecewise-linear interpolation weights (constant extrapolation)."""
    return np.array([knot_weights(e, knots) for e in x])


class Scale:
    """h(eta_i, M_j) = phi_i * f_i(M_j),
    f_i(M) = sum_k lam_ik (1/sig_i) g_k((M - a - b (eta_i - 2.5)) / sig_i),
    g_k(z) = sum_m c_km N(z | z_m, bw^2) with sum_m c_km z_m = 0,
    log sig piecewise linear in eta."""

    def __init__(self, A, B, S, eta_c, Mc, lam, Ps, zc, bw):
        self.A, self.B, self.S = A, B, S
        self.eta_c, self.Mc, self.lam, self.Ps, self.zc, self.bw = eta_c, Mc, lam, Ps, zc, bw
        self.dM = Mc[1] - Mc[0]
        self.x = eta_c - ETA_REF

    def dens(self, par, c, grad=False):
        a, b = par[0], par[1]
        ls = self.Ps @ par[2:]
        sig = np.exp(ls)
        m = a + b * self.x
        d = (self.Mc[None, :] - m[:, None]) / (sig[:, None] * self.bw)       # I x J
        u = d[:, :, None] - (self.zc / self.bw)[None, None, :]              # I x J x Lz
        Kern = np.exp(-0.5 * u * u) / (np.sqrt(2 * np.pi) * self.bw * sig[:, None, None])
        w = self.lam @ c                                                    # I x Lz
        f = np.einsum('ijm,im->ij', Kern, w)
        if not grad:
            return f, Kern, w
        Ku = np.einsum('ijm,im->ij', Kern * u, w)
        fm = Ku / (sig[:, None] * self.bw)       # df/dm_i
        fs = Ku * d - f                          # df/dlog sig_i
        return f, fm, fs

    def Q(self, par, c, C):
        f, fm, fs = self.dens(par, c, grad=True)
        ok = C > 0
        lf = np.log(np.maximum(f, 1e-300))
        q = np.sum(C[ok] * lf[ok])
        r = np.where(ok, C / np.maximum(f, 1e-300), 0.0)
        gm = (r * fm).sum(1); gs = (r * fs).sum(1)
        g = np.concatenate([[gm.sum(), gm @ self.x], self.Ps.T @ gs])
        return -q, -g

    def em(self, par, c, phi, n_iter=200, theta_every=3, verbose=False, deadline=None, tol=1e-4):
        from scipy.optimize import minimize, brentq
        ll_old = -np.inf
        zc = self.zc
        obs = None; ll = -np.inf
        for it in range(n_iter):
            f, Kern, w = self.dens(par, c)
            H = phi[:, None] * f * self.dM
            G, D, tot, ll = GD(H, self.A, self.B, self.S)
            C = H * (G + tot - D[None, :])
            obs = (H * G).sum(1)
            phi = C.sum(1); phi = phi / phi.sum()
            # scatter-shape weights: nested EM step, mean-zero constraint by empirical-likelihood tilt
            R = np.where(f > 0, C / np.maximum(f, 1e-300), 0.0)
            T = np.einsum('ij,ijm->im', R, Kern)                 # I x Lz
            n = c * (self.lam.T @ T)                             # K x Lz
            cn = np.empty_like(c)
            for k in range(c.shape[0]):
                nk = n[k] / n[k].sum()
                pos = nk > 1e-14
                zp = zc[pos]; npk = nk[pos]
                fn = lambda v: np.sum(npk * zp / (1 + v * zp))
                lo = -1.0 / zp.max() * (1 - 1e-9); hi = -1.0 / zp.min() * (1 - 1e-9)
                try:
                    v = brentq(fn, lo, hi)
                except Exception:
                    v = 0.0
                ck = np.where(pos, nk / (1 + v * zc), 0.0)
                cn[k] = ck / ck.sum()
            c = cn
            if it % theta_every == 0:
                res = minimize(self.Q, par, args=(c, C), jac=True, method='L-BFGS-B',
                               options=dict(maxiter=4, maxcor=8))
                if np.all(np.isfinite(res.x)):
                    par = res.x
            if verbose and it % 20 == 0:
                print('s3', it, '%.3f' % ll, np.round(par, 4), file=sys.stderr)
            if it > 40 and abs(ll - ll_old) < tol:
                break
            ll_old = ll
            if deadline is not None and time.time() > deadline:
                break
        return par, c, phi, obs, ll


@njit(cache=False)
def _dens(m, sig, w, Mc, zc, bw):
    I = m.shape[0]; J = Mc.shape[0]; Lz = zc.shape[0]
    f = np.zeros((I, J)); Ku = np.zeros((I, J)); d = np.zeros((I, J))
    dz = zc[1] - zc[0]
    nrm = 1.0 / (math.sqrt(2 * math.pi) * bw)
    for i in range(I):
        isb = 1.0 / (sig[i] * bw)
        for j in range(J):
            dd = (Mc[j] - m[i]) * isb
            d[i, j] = dd
            zz = dd * bw
            m0 = int(math.floor((zz - 6.0 * bw - zc[0]) / dz))
            m1 = int(math.ceil((zz + 6.0 * bw - zc[0]) / dz)) + 1
            if m0 < 0:
                m0 = 0
            if m1 > Lz:
                m1 = Lz
            a = 0.0; b = 0.0
            for q in range(m0, m1):
                u = dd - zc[q] / bw
                k = math.exp(-0.5 * u * u) * w[i, q]
                a += k; b += k * u
            f[i, j] = a * nrm / sig[i]
            Ku[i, j] = b * nrm / sig[i]
    return f, Ku, d


@njit(cache=False)
def _T(R, m, sig, Mc, zc, bw):
    I = m.shape[0]; J = Mc.shape[0]; Lz = zc.shape[0]
    T = np.zeros((I, Lz))
    dz = zc[1] - zc[0]
    nrm = 1.0 / (math.sqrt(2 * math.pi) * bw)
    for i in range(I):
        isb = 1.0 / (sig[i] * bw)
        for j in range(J):
            if R[i, j] == 0.0:
                continue
            dd = (Mc[j] - m[i]) * isb
            zz = dd * bw
            m0 = int(math.floor((zz - 6.0 * bw - zc[0]) / dz))
            m1 = int(math.ceil((zz + 6.0 * bw - zc[0]) / dz)) + 1
            if m0 < 0:
                m0 = 0
            if m1 > Lz:
                m1 = Lz
            rr = R[i, j] * nrm / sig[i]
            for q in range(m0, m1):
                u = dd - zc[q] / bw
                T[i, q] += rr * math.exp(-0.5 * u * u)
    return T


def pw_matrix(x, knots):
    """Rows: piecewise-linear interpolation weights (constant extrapolation)."""
    return np.array([knot_weights(e, knots) for e in x])


class Scale:
    """h(eta_i, M_j) = phi_i * f_i(M_j),
    f_i(M) = sum_k lam_ik (1/sig_i) g_k((M - a - b (eta_i - 2.5)) / sig_i),
    g_k(z) = sum_m c_km N(z | z_m, bw^2) with sum_m c_km z_m = 0,
    log sig piecewise linear in eta."""

    def __init__(self, A, B, S, eta_c, Mc, lam, Ps, zc, bw):
        self.A, self.B, self.S = A, B, S
        self.eta_c, self.Mc, self.lam, self.Ps, self.zc, self.bw = eta_c, Mc, lam, Ps, zc, bw
        self.dM = Mc[1] - Mc[0]
        self.x = eta_c - ETA_REF

    def dens(self, par, c, grad=False):
        sig = np.exp(self.Ps @ par[2:])
        m = par[0] + par[1] * self.x
        w = self.lam @ c
        f, Ku, d = _dens(m, sig, w, self.Mc, self.zc, self.bw)
        if not grad:
            return f, m, sig
        fm = Ku / (sig[:, None] * self.bw)       # df/dm_i
        fs = Ku * d - f                          # df/dlog sig_i
        return f, fm, fs

    def Q(self, par, c, C):
        f, fm, fs = self.dens(par, c, grad=True)
        ok = C > 0
        lf = np.log(np.maximum(f, 1e-300))
        q = np.sum(C[ok] * lf[ok])
        r = np.where(ok, C / np.maximum(f, 1e-300), 0.0)
        gm = (r * fm).sum(1); gs = (r * fs).sum(1)
        g = np.concatenate([[gm.sum(), gm @ self.x], self.Ps.T @ gs])
        return -q, -g

    def step(self, state):
        """One generalized-EM step.  Returns new state, log-likelihood of the input state."""
        from scipy.optimize import minimize, brentq
        par, c, phi = state
        zc = self.zc
        f, m, sig = self.dens(par, c)
        H = phi[:, None] * f * self.dM
        G, D, tot, ll = GD(H, self.A, self.B, self.S)
        if not np.isfinite(ll):
            return state, -np.inf
        C = H * (G + tot - D[None, :])
        self.obs = (H * G).sum(1)
        phi = C.sum(1); phi = phi / phi.sum()
        # scatter-shape weights: nested EM step, mean-zero constraint by empirical-likelihood tilt
        R = np.where(f > 0, C / np.maximum(f, 1e-300), 0.0)
        T = _T(R, m, sig, self.Mc, zc, self.bw)              # I x Lz
        n = c * (self.lam.T @ T)                             # K x Lz
        cn = np.empty_like(c)
        for k in range(c.shape[0]):
            nk = n[k] / n[k].sum()
            pos = nk > 1e-14
            zp = zc[pos]; npk = nk[pos]
            fn = lambda v: np.sum(npk * zp / (1 + v * zp))
            lo = -1.0 / zp.max() * (1 - 1e-9); hi = -1.0 / zp.min() * (1 - 1e-9)
            try:
                v = brentq(fn, lo, hi)
            except Exception:
                v = 0.0
            ck = np.where(pos, nk / (1 + v * zc), 0.0)
            cn[k] = ck / ck.sum()
        res = minimize(self.Q, par, args=(cn, C), jac=True, method='L-BFGS-B',
                       options=dict(maxiter=4, maxcor=8))
        if np.all(np.isfinite(res.x)):
            par = res.x
        return (par, cn, phi), ll

    def em(self, par, c, phi, n_iter=200, verbose=False, deadline=None, tol=2e-4):
        s0 = (par, c, phi)
        ll_prev = -np.inf
        ll0 = -np.inf
        for it in range(n_iter):
            s1, ll0 = self.step(s0)
            s2, ll1 = self.step(s1)
            r = [x1 - x0 for x0, x1 in zip(s0, s1)]
            v = [(x2 - x1) - rr for x1, x2, rr in zip(s1, s2, r)]
            rn = np.sqrt(sum((x * x).sum() for x in r)); vn = np.sqrt(sum((x * x).sum() for x in v))
            nxt = s2
            if vn > 0:
                al = -max(1.0, min(rn / vn, 32.0))
                if al < -1.0:
                    se = [x0 - 2 * al * rr + al * al * vv for x0, rr, vv in zip(s0, r, v)]
                    ce = np.maximum(se[1], 0.0); ce /= ce.sum(1, keepdims=True)
                    pe = np.maximum(se[2], 0.0); pe /= pe.sum()
                    s3, lle = self.step((se[0], ce, pe))
                    if np.isfinite(lle) and lle >= ll1:
                        nxt = s3
            s0 = nxt
            if verbose and it % 5 == 0:
                print('s3', it, '%.3f' % ll1, np.round(s0[0], 4), '%.1f' % time.time(), file=sys.stderr)
            if it > 8 and abs(ll1 - ll_prev) < tol:
                break
            ll_prev = ll1
            if deadline is not None and time.time() > deadline:
                break
        return s0[0], s0[1], s0[2], self.obs, ll1


@njit(cache=False)
def _dens(m, sig, w, Mc, zc, bw):
    I = m.shape[0]; J = Mc.shape[0]; Lz = zc.shape[0]
    f = np.zeros((I, J)); Ku = np.zeros((I, J)); d = np.zeros((I, J))
    dz = zc[1] - zc[0]
    nrm = 1.0 / (math.sqrt(2 * math.pi) * bw)
    for i in range(I):
        isb = 1.0 / (sig[i] * bw)
        for j in range(J):
            dd = (Mc[j] - m[i]) * isb
            d[i, j] = dd
            zz = dd * bw
            m0 = int(math.floor((zz - 6.0 * bw - zc[0]) / dz))
            m1 = int(math.ceil((zz + 6.0 * bw - zc[0]) / dz)) + 1
            if m0 < 0:
                m0 = 0
            if m1 > Lz:
                m1 = Lz
            a = 0.0; b = 0.0
            for q in range(m0, m1):
                u = dd - zc[q] / bw
                k = math.exp(-0.5 * u * u) * w[i, q]
                a += k; b += k * u
            f[i, j] = a * nrm / sig[i]
            Ku[i, j] = b * nrm / sig[i]
    return f, Ku, d


@njit(cache=False)
def _T(R, m, sig, Mc, zc, bw):
    I = m.shape[0]; J = Mc.shape[0]; Lz = zc.shape[0]
    T = np.zeros((I, Lz))
    dz = zc[1] - zc[0]
    nrm = 1.0 / (math.sqrt(2 * math.pi) * bw)
    for i in range(I):
        isb = 1.0 / (sig[i] * bw)
        for j in range(J):
            if R[i, j] == 0.0:
                continue
            dd = (Mc[j] - m[i]) * isb
            zz = dd * bw
            m0 = int(math.floor((zz - 6.0 * bw - zc[0]) / dz))
            m1 = int(math.ceil((zz + 6.0 * bw - zc[0]) / dz)) + 1
            if m0 < 0:
                m0 = 0
            if m1 > Lz:
                m1 = Lz
            rr = R[i, j] * nrm / sig[i]
            for q in range(m0, m1):
                u = dd - zc[q] / bw
                T[i, q] += rr * math.exp(-0.5 * u * u)
    return T


def pw_matrix(x, knots):
    """Rows: piecewise-linear interpolation weights (constant extrapolation)."""
    return np.array([knot_weights(e, knots) for e in x])


class Scale:
    """h(eta_i, M_j) = phi_i * f_i(M_j),
    f_i(M) = sum_k lam_ik (1/sig_i) g_k((M - a - b (eta_i - 2.5)) / sig_i),
    g_k(z) = sum_m c_km N(z | z_m, bw^2) with sum_m c_km z_m = 0,
    log sig piecewise linear in eta."""

    def __init__(self, A, B, S, eta_c, Mc, lam, Ps, zc, bw):
        self.A, self.B, self.S = A, B, S
        self.eta_c, self.Mc, self.lam, self.Ps, self.zc, self.bw = eta_c, Mc, lam, Ps, zc, bw
        self.dM = Mc[1] - Mc[0]
        self.x = eta_c - ETA_REF
        self.sd1 = 0.5; self.sd2 = 0.2

    def dens(self, par, c, grad=False):
        sig = np.exp(self.Ps @ par[2:])
        m = par[0] + par[1] * self.x
        w = self.lam @ c
        f, Ku, d = _dens(m, sig, w, self.Mc, self.zc, self.bw)
        if not grad:
            return f, m, sig
        fm = Ku / (sig[:, None] * self.bw)       # df/dm_i
        fs = Ku * d - f                          # df/dlog sig_i
        return f, fm, fs

    def Q(self, par, c, C):
        f, fm, fs = self.dens(par, c, grad=True)
        ok = C > 0
        lf = np.log(np.maximum(f, 1e-300))
        q = np.sum(C[ok] * lf[ok])
        r = np.where(ok, C / np.maximum(f, 1e-300), 0.0)
        gm = (r * fm).sum(1); gs = (r * fs).sum(1)
        g = np.concatenate([[gm.sum(), gm @ self.x], self.Ps.T @ gs])
        pen, gpen = self.penalty(par)
        g[2:] -= gpen
        return -(q - pen), -g

    def penalty(self, par):
        """Weak smoothness prior on the log-sigma knots (only matters where data are absent)."""
        th = par[2:]
        if len(th) < 3:
            return 0.0, np.zeros(len(th))
        D1 = np.diff(np.eye(len(th)), axis=0); D2 = np.diff(np.eye(len(th)), 2, axis=0)
        P = D1.T @ D1 / self.sd1 ** 2 + D2.T @ D2 / self.sd2 ** 2
        return 0.5 * th @ P @ th, P @ th

    def step(self, state):
        """One generalized-EM step.  Returns new state, log-likelihood of the input state."""
        from scipy.optimize import minimize, brentq
        par, c, phi = state
        zc = self.zc
        f, m, sig = self.dens(par, c)
        H = phi[:, None] * f * self.dM
        G, D, tot, ll = GD(H, self.A, self.B, self.S)
        ll -= self.penalty(par)[0]
        if not np.isfinite(ll):
            return state, -np.inf
        C = H * (G + tot - D[None, :])
        self.obs = (H * G).sum(1)
        phi = C.sum(1); phi = phi / phi.sum()
        # scatter-shape weights: nested EM step, mean-zero constraint by empirical-likelihood tilt
        R = np.where(f > 0, C / np.maximum(f, 1e-300), 0.0)
        T = _T(R, m, sig, self.Mc, zc, self.bw)              # I x Lz
        n = c * (self.lam.T @ T)                             # K x Lz
        cn = np.empty_like(c)
        for k in range(c.shape[0]):
            nk = n[k] / n[k].sum()
            pos = nk > 1e-14
            zp = zc[pos]; npk = nk[pos]
            fn = lambda v: np.sum(npk * zp / (1 + v * zp))
            lo = -1.0 / zp.max() * (1 - 1e-9); hi = -1.0 / zp.min() * (1 - 1e-9)
            try:
                v = brentq(fn, lo, hi)
            except Exception:
                v = 0.0
            ck = np.where(pos, nk / (1 + v * zc), 0.0)
            cn[k] = ck / ck.sum()
        res = minimize(self.Q, par, args=(cn, C), jac=True, method='L-BFGS-B',
                       options=dict(maxiter=4, maxcor=8))
        if np.all(np.isfinite(res.x)):
            par = res.x
        return (par, cn, phi), ll

    def em(self, par, c, phi, n_iter=200, verbose=False, deadline=None, tol=2e-4):
        s0 = (par, c, phi)
        ll_prev = -np.inf
        ll0 = -np.inf
        for it in range(n_iter):
            s1, ll0 = self.step(s0)
            s2, ll1 = self.step(s1)
            r = [x1 - x0 for x0, x1 in zip(s0, s1)]
            v = [(x2 - x1) - rr for x1, x2, rr in zip(s1, s2, r)]
            rn = np.sqrt(sum((x * x).sum() for x in r)); vn = np.sqrt(sum((x * x).sum() for x in v))
            nxt = s2
            if vn > 0:
                al = -max(1.0, min(rn / vn, 32.0))
                if al < -1.0:
                    se = [x0 - 2 * al * rr + al * al * vv for x0, rr, vv in zip(s0, r, v)]
                    ce = np.maximum(se[1], 0.0); ce /= ce.sum(1, keepdims=True)
                    pe = np.maximum(se[2], 0.0); pe /= pe.sum()
                    s3, lle = self.step((se[0], ce, pe))
                    if np.isfinite(lle) and lle >= ll1:
                        nxt = s3
            s0 = nxt
            if verbose and it % 5 == 0:
                print('s3', it, '%.3f' % ll1, np.round(s0[0], 4), '%.1f' % time.time(), file=sys.stderr)
            if it > 8 and abs(ll1 - ll_prev) < tol:
                break
            ll_prev = ll1
            if deadline is not None and time.time() > deadline:
                break
        return s0[0], s0[1], s0[2], self.obs, ll1


def run(df, info, verbose=False, t0=None, sig_knots=(2.05, 2.2, 2.35, 2.5, 2.65, 2.8),
        shape_knots=(2.3, 2.7), dM=0.05, d_eta=0.02, max_iter=120, budget=400.0, bw=0.25):
    t0 = time.time() if t0 is None else t0
    cz = df['cz'].to_numpy(float); mag = df['mag'].to_numpy(float)
    me = df['mag_err'].to_numpy(float); x = df['logw'].to_numpy(float)
    le = df['logw_err'].to_numpy(float)
    mlim = float(info['mag_limit']); sv = float(info['sigma_v'])
    y = mag - (5 * np.log10(np.maximum(cz, 50.0)) + 15)
    Mlo = np.floor(y.min() - 1.5); Mhi = np.ceil(y.max() + 1.0)
    xlo = max(np.min(x - 3 * le), 1.0); xhi = min(np.max(x + 3 * le), 3.6)

    # ---- stage 1 (coarse free 2-D histogram) -> rough line
    dM1 = 0.1
    M_edges1 = np.arange(Mlo, Mhi + 0.5 * dM1, dM1)
    eta_edges1 = np.arange(xlo, xhi + 0.03, 0.03)
    B1, S1 = build_BS(cz, mag, me, mlim, sv, M_edges1, R=21)
    A1 = build_A(x, le, eta_edges1)
    H1 = stage1(A1, B1, S1, len(eta_edges1) - 1, len(M_edges1) - 1)
    a0, b0 = line_from_H(H1, A1, B1, S1, 0.5 * (eta_edges1[1:] + eta_edges1[:-1]),
                         0.5 * (M_edges1[1:] + M_edges1[:-1]))
    del B1, S1, A1
    if verbose:
        print('stage1', a0, b0, time.time() - t0, file=sys.stderr)
    b0 = float(np.clip(b0, -14.0, -2.0))

    # ---- stage 2: scale-family model
    eta_edges = np.arange(xlo, xhi + d_eta, d_eta)
    eta_c = 0.5 * (eta_edges[1:] + eta_edges[:-1])
    Mlo2 = min(Mlo, np.floor(a0 + b0 * (xhi - ETA_REF) - 2.5))
    Mhi2 = max(Mhi, np.ceil(a0 + b0 * (xlo - ETA_REF) + 3.0))
    M_edges = Mlo2 + dM * np.arange(int(round((Mhi2 - Mlo2) / dM)) + 1)
    Mc = 0.5 * (M_edges[1:] + M_edges[:-1])
    B, S = build_BS(cz, mag, me, mlim, sv, M_edges)
    A = build_A(x, le, eta_edges)
    if verbose:
        print('kernels', len(eta_c), len(Mc), time.time() - t0, file=sys.stderr)
    sig_knots = np.asarray(sig_knots, float); shape_knots = np.asarray(shape_knots, float)
    lam = pw_matrix(eta_c, shape_knots); Ps = pw_matrix(eta_c, sig_knots)
    zc = np.arange(-6.0, 6.0001, 0.2)
    c = np.exp(-0.5 * zc ** 2 / max(1 - bw * bw, 0.5)); c /= c.sum()
    c = np.repeat(c[None, :], len(shape_knots), 0)
    par = np.concatenate([[a0, b0], np.full(len(sig_knots), np.log(0.45))])
    phi = np.full(len(eta_c), 1.0 / len(eta_c))
    mdl = Scale(A, B, S, eta_c, Mc, lam, Ps, zc, bw)
    par, c, phi, obs, ll = mdl.em(par, c, phi, n_iter=max_iter,
                                  verbose=verbose, deadline=t0 + budget)
    a, b = float(par[0]), float(par[1])
    zf = np.linspace(-9, 9, 3601)
    out = []
    for e in ETA_Q:
        wk = knot_weights(e, shape_knots) @ c
        sg = float(np.exp(knot_weights(e, sig_knots) @ par[2:]))
        cdf = wk @ ndtr((zf[None, :] - zc[:, None]) / bw)
        qs = np.interp([0.1, 0.9], cdf, zf) * sg
        out.append([float(qs[0]), float(qs[1])])
    dbg = dict(par=par, c=c, phi=phi, obs=obs, eta_c=eta_c, ll=ll, zc=zc)
    return a, b, out, dbg


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()
    import pandas as pd
    df = pd.read_csv(os.path.join(args.data_dir, 'galaxies.csv'))
    with open(os.path.join(args.data_dir, 'survey.json')) as f:
        info = json.load(f)
    a, b, q, dbg = run(df, info, verbose=args.verbose, t0=t0)
    if args.verbose:
        print('par', dbg['par'], 'time', time.time() - t0, file=sys.stderr)
    with open(args.output, 'w') as f:
        json.dump({'zero_point': a, 'slope': b, 'scatter_quantiles': q}, f)


if __name__ == '__main__':
    main()

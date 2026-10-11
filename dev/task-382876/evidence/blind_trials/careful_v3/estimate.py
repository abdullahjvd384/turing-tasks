#!/usr/bin/env python3
"""Incubation-period estimator for exported cases with exposure windows.

Model (conditional on each case's stay (arrival A, departure D)):
  P(infection on day d | A, D)  ~  Lambda_d * r(d - A, D - d),   d = A..D
  onset day O = floor(d + u + X), u = within-day infection time, X ~ incubation f
  observed only if O <= T.
Likelihood per case: sum_d w_d pi_{O-d} / sum_d w_d Pi_{T-d}.
Lambda (daily force of infection), r (position relative risk) and f (incubation
density, piecewise constant on a fine grid) are all estimated nonparametrically
with roughness penalties.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize
import scipy.sparse as sp

from numba import njit

XMAX = 21.0


@njit(cache=False, fastmath=False)
def _ll_kernel(pi, Pi, ell, rho, sA, sL, sn, cstart, cO, cn, ridx, T, J):
    S = sA.shape[0]
    K = ridx.shape[1]
    ll = 0.0
    g_ell = np.zeros(ell.shape[0])
    g_rho = np.zeros(rho.shape[0])
    gpi = np.zeros(J)
    gPi = np.zeros(J)
    w = np.empty(K)
    glw = np.empty(K)
    for s in range(S):
        A = sA[s]; L = sL[s]
        mx = -1e300
        for k in range(L):
            v = ell[A + k] + rho[ridx[s, k]]
            w[k] = v
            if v > mx:
                mx = v
        den = 0.0
        for k in range(L):
            w[k] = np.exp(w[k] - mx)
            j = T - A - k
            if j > J - 1:
                j = J - 1
            den += w[k] * Pi[j]
            glw[k] = 0.0
        ll -= sn[s] * np.log(den)
        a = sn[s] / den
        for k in range(L):
            j = T - A - k
            if j > J - 1:
                j = J - 1
            glw[k] -= a * w[k] * Pi[j]
            gPi[j] -= a * w[k]
        for c in range(cstart[s], cstart[s + 1]):
            O = cO[c]
            num = 0.0
            for k in range(L):
                j = O - A - k
                if j >= 0 and j < J:
                    num += w[k] * pi[j]
            if num < 1e-300:
                num = 1e-300
            ll += cn[c] * np.log(num)
            b = cn[c] / num
            for k in range(L):
                j = O - A - k
                if j >= 0 and j < J:
                    glw[k] += b * w[k] * pi[j]
                    gpi[j] += b * w[k]
        for k in range(L):
            g_ell[A + k] += glw[k]
            g_rho[ridx[s, k]] += glw[k]
    return ll, g_ell, g_rho, gpi, gPi


@njit(cache=False)
def _marg_kernel(Pi, ell, rho, nu, psi, cAL, ridx_map, T, TB, K, J):
    ll = 0.0
    g_ell = np.zeros(ell.shape[0]); g_rho = np.zeros(rho.shape[0])
    g_nu = np.zeros(nu.shape[0]); g_psi = np.zeros(psi.shape[0]); gPi = np.zeros(J)
    t = np.empty(K); e = np.empty(K)
    for A in range(TB + 1):
        Lmax = min(K, TB - A + 1)
        for L in range(1, Lmax + 1):
            E = 0.0
            for k in range(L):
                j = T - A - k
                if j > J - 1:
                    j = J - 1
                ev = np.exp(ell[A + k] + rho[ridx_map[k, L - 1 - k]])
                e[k] = ev
                t[k] = ev * Pi[j]
                E += t[k]
            mu = np.exp(nu[A] + psi[L - 1]) * E
            c = cAL[A, L - 1]
            if c > 0:
                ll += c * np.log(mu)
            ll -= mu
            g_nu[A] += c - mu
            g_psi[L - 1] += c - mu
            coef = (c - mu) / E
            for k in range(L):
                j = T - A - k
                if j > J - 1:
                    j = J - 1
                g_ell[A + k] += coef * t[k]
                g_rho[ridx_map[k, L - 1 - k]] += coef * t[k]
                gPi[j] += coef * e[k]
    return ll, g_ell, g_rho, g_nu, g_psi, gPi


class Model:
    def __init__(self, A, D, O, T, TB, h=0.25, Kmax=None, lam_f=5.0, lam_l=100.0,
                 lam_r=(0.1, 3.0), nsub=8, rstruct='sep', lam_ab=(0.0, 20.0), lam_c=(1.0, 0.0, 0.0),
                 free0=False, marg=False, fcoord='x', forder=3, Kc=4, lam_cat=0.01, taus=(0.25, 0.7, 1.5, 3.0), lam_exp=0.1):
        A = np.asarray(A, int); D = np.asarray(D, int); O = np.asarray(O, int)
        self.T, self.TB = int(T), int(TB)
        L = D - A + 1
        self.K = int(L.max()) if Kmax is None else int(Kmax)
        K = self.K
        self.ndays = int(max(D.max(), TB)) + 1
        # --- incubation bins
        self.h = h
        self.B = int(round(XMAX / h))
        self.J = int(np.ceil(XMAX)) + 1  # j = 0..21 (u + X < 22)
        self.M = self._build_M(nsub)  # (J, B)
        self.Pf = self._build_Pf(fcoord, forder, lam_f)
        # --- unique stays and cells
        stays, sinv = np.unique(np.stack([A, D], 1), axis=0, return_inverse=True)
        sinv = sinv.ravel()
        self.S = len(stays)
        self.sA, self.sD = stays[:, 0], stays[:, 1]
        self.sL = self.sD - self.sA + 1
        self.sn = np.bincount(sinv, minlength=self.S).astype(float)
        cells, cinv = np.unique(np.stack([sinv, O], 1), axis=0, return_inverse=True)
        cinv = cinv.ravel()
        self.cs = cells[:, 0]; self.cO = cells[:, 1]
        self.cn = np.bincount(cinv, minlength=len(cells)).astype(float)
        self.C = len(cells)
        self.cstart = np.searchsorted(self.cs, np.arange(self.S + 1)).astype(np.int64)
        self.Cmat = sp.csr_matrix((np.ones(self.C), (self.cs, np.arange(self.C))), shape=(self.S, self.C))
        # --- index arrays
        kk = np.arange(K)[None, :]
        self.valid = kk < self.sL[:, None]  # (S,K)
        self.day = np.where(self.valid, self.sA[:, None] + kk, 0)
        mm = self.sL[:, None] - 1 - kk
        # r table index for (k,m), k+m <= K-1
        self.ridx_map = -np.ones((K, K), int)
        cnt = 0
        self.rk, self.rm = [], []
        for k in range(K):
            for m in range(K - k):
                self.ridx_map[k, m] = cnt; cnt += 1
                self.rk.append(k); self.rm.append(m)
        self.rk = np.array(self.rk); self.rm = np.array(self.rm)
        self.NR = cnt
        self.ridx = np.where(self.valid, self.ridx_map[np.clip(kk, 0, K - 1) * np.ones_like(mm), np.clip(mm, 0, K - 1)], 0)
        # cell J index: j = O - A - k
        jj = self.cO[:, None] - self.sA[self.cs][:, None] - kk
        self.cvalid = self.valid[self.cs] & (jj >= 0) & (jj < self.J)
        self.cj = np.where(self.cvalid, jj, 0)
        # denominator index: T - A - k  (>= 0), capped at J-1 (Pi=1 beyond)
        tj = self.T - self.sA[:, None] - kk
        self.tj = np.clip(tj, 0, self.J - 1)
        # neighbour pairs for r penalties
        pk, pm = [], []
        for k in range(K):
            for m in range(K - k):
                if k + 1 + m <= K - 1:
                    pk.append((self.ridx_map[k, m], self.ridx_map[k + 1, m]))
                if k + m + 1 <= K - 1:
                    pm.append((self.ridx_map[k, m], self.ridx_map[k, m + 1]))
        self.pk = np.array(pk); self.pm = np.array(pm)
        # second-order pairs
        tk, tm = [], []
        for k in range(K):
            for m in range(K - k):
                if k + 2 + m <= K - 1:
                    tk.append((self.ridx_map[k, m], self.ridx_map[k + 1, m], self.ridx_map[k + 2, m]))
                if k + m + 2 <= K - 1:
                    tm.append((self.ridx_map[k, m], self.ridx_map[k, m + 1], self.ridx_map[k, m + 2]))
        self.tk = np.array(tk).reshape(-1, 3); self.tm = np.array(tm).reshape(-1, 3)
        def dmat(pairs, coefs):
            n = len(pairs)
            rows = np.repeat(np.arange(n), pairs.shape[1])
            vals = np.tile(coefs, n)
            return sp.csr_matrix((vals, (rows, pairs.ravel())), shape=(n, self.NR))
        D1 = sp.vstack([dmat(self.pk, [-1, 1]), dmat(self.pm, [-1, 1])])
        D2 = sp.vstack([dmat(self.tk, [1, -2, 1]), dmat(self.tm, [1, -2, 1])])
        self.Q1 = (D1.T @ D1).tocsr(); self.Q2 = (D2.T @ D2).tocsr()
        # hyper-parameters
        self.lam_f = lam_f
        self.lam_l = lam_l
        self.lam_r = lam_r
        NR = self.NR
        ridge = 1e-4
        self.rfun = None
        if rstruct == 'expmult':
            rk = self.rk.astype(float); rm = self.rm.astype(float)
            def rfun(z):
                ua, va, ub, vb = z
                al = np.exp(ua) - 1; ta = np.exp(va)
                be = np.exp(ub) - 1; tb = np.exp(vb)
                ea = np.exp(-rk / ta); eb = np.exp(-rm / tb)
                Fa = 1 + al * ea; Fb = 1 + be * eb
                rho = np.log(Fa) + np.log(Fb)
                J = np.empty((len(rk), 4))
                J[:, 0] = np.exp(ua) * ea / Fa
                J[:, 1] = al * ea * (rk / ta) / Fa
                J[:, 2] = np.exp(ub) * eb / Fb
                J[:, 3] = be * eb * (rm / tb) / Fb
                return rho, J
            self.rfun = rfun
            self.Rb = sp.csr_matrix((NR, 4))
            P = sp.diags([1e-3, 0.5, 1e-3, 0.5])
            self.rinit = np.array([0.0, 0.0, 0.0, 0.0])
        elif rstruct == 'flat':
            self.Rb = sp.csr_matrix((NR, 1))
            P = sp.identity(1)
        elif rstruct == 'cat':
            ck = np.minimum(self.rk, Kc); cm = np.minimum(self.rm, Kc)
            Ek = sp.csr_matrix((np.ones(NR), (np.arange(NR), ck)), shape=(NR, Kc + 1))
            Em = sp.csr_matrix((np.ones(NR), (np.arange(NR), cm)), shape=(NR, Kc + 1))
            self.Rb = sp.hstack([Ek, Em]).tocsr()
            P = lam_cat * sp.identity(2 * Kc + 2)
        elif rstruct == 'expb':
            cols = []
            for tau in taus:
                cols.append(np.exp(-self.rk / tau))
            for tau in taus:
                cols.append(np.exp(-self.rm / tau))
            self.Rb = sp.csr_matrix(np.stack(cols, 1))
            P = lam_exp * sp.identity(len(cols))
        elif rstruct == 'full':
            self.Rb = sp.identity(NR, format='csr')
            P = lam_r[0] * self.Q1 + lam_r[1] * self.Q2 + ridge * sp.identity(NR)
        else:
            # log r(k,m) = a(k) + b(m) + c(k,m)
            Ek = sp.csr_matrix((np.ones(NR), (np.arange(NR), self.rk)), shape=(NR, K))
            Em = sp.csr_matrix((np.ones(NR), (np.arange(NR), self.rm)), shape=(NR, K))
            if rstruct == 'sep':
                self.Rb = sp.hstack([Ek, Em]).tocsr()
            else:
                self.Rb = sp.hstack([Ek, Em, sp.identity(NR)]).tocsr()
            def d1(n, skip0):
                M = sp.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n)).tocsr()
                if skip0:
                    M = M[1:]
                return M
            def d2(n, skip0):
                M = sp.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n)).tocsr()
                if skip0:
                    M = M[1:]
                return M
            Dab1 = d1(K, free0); Dab2 = d2(K, free0)
            Pab = lam_ab[0] * (Dab1.T @ Dab1) + lam_ab[1] * (Dab2.T @ Dab2) + ridge * sp.identity(K)
            Pc = lam_c[0] * sp.identity(NR) + lam_c[1] * self.Q1 + lam_c[2] * self.Q2 + ridge * sp.identity(NR)
            P = sp.block_diag([Pab, Pab]) if rstruct == 'sep' else sp.block_diag([Pab, Pab, Pc])
        self.Pr = sp.csr_matrix(P)
        self.np_f, self.np_l, self.np_r = self.B, self.ndays, self.Rb.shape[1]
        self.marg = marg
        if marg:
            self.cAL = np.zeros((self.TB + 1, K))
            np.add.at(self.cAL, (A, L - 1), 1.0)
            self.np_m = (self.TB + 1) + K
        else:
            self.np_m = 0

    def _build_Pf(self, coord, order, lam):
        xc = (np.arange(self.B) + 0.5) * self.h
        u = xc if coord == 'x' else np.log(xc)
        n = self.B; k = order
        rows, cols, vals, wts = [], [], [], []
        for i in range(n - k):
            uu = u[i:i + k + 1]
            # weights of k-th derivative of interpolating polynomial
            V = np.vander(uu - uu.mean(), k + 1, increasing=True)
            e = np.zeros(k + 1)
            e[k] = math.factorial(k)
            wgt = np.linalg.solve(V.T, e)
            rows += [i] * (k + 1); cols += list(range(i, i + k + 1)); vals += list(wgt)
            wts.append((uu[-1] - uu[0]) / k)
        Dm = sp.csr_matrix((vals, (rows, cols)), shape=(n - k, n))
        W = sp.diags(np.array(wts))
        return (lam * (Dm.T @ W @ Dm)).tocsr()

    def _build_M(self, nsub):
        # M[j,b] = P(j <= u + X < j+1 | X ~ U(bin b), u ~ U(0,1))
        B, h, J = self.B, self.h, self.J
        M = np.zeros((J, B))
        xs = (np.arange(nsub) + 0.5) / nsub
        for b in range(B):
            for s in xs:
                x = (b + s) * h
                # u + x in [x, x+1): overlap with [j, j+1)
                j0 = int(np.floor(x))
                frac = x - j0
                M[j0, b] += (1 - frac) / nsub
                if j0 + 1 < J:
                    M[j0 + 1, b] += frac / nsub
        return M

    def unpack(self, x):
        a = self.np_f; b = a + self.np_l; c = b + self.np_r
        return x[:a], x[a:b], x[b:c]

    def unpack_m(self, x):
        c = self.np_f + self.np_l + self.np_r
        xm = x[c:]
        return xm[:self.TB + 1], xm[self.TB + 1:]

    def objective(self, x):
        th, ell, zr = self.unpack(x)
        if self.rfun is None:
            rho = self.Rb @ zr
        else:
            rho, Jr = self.rfun(zr)
        # incubation
        th0 = th - th.max()
        e = np.exp(th0); p = e / e.sum()
        pi = self.M @ p
        Pi = np.cumsum(pi)
        ll, g_ell, g_rho, gpi, gPi = _ll_kernel(pi, Pi, ell, rho, self.sA, self.sL, self.sn, self.cstart,
                                                self.cO, self.cn, self.ridx, self.T, self.J)
        gm = np.zeros(0)
        if self.marg:
            nu, psi = self.unpack_m(x)
            ll2, ge2, gr2, gnu, gpsi, gPi2 = _marg_kernel(Pi, ell, rho, nu, psi, self.cAL, self.ridx_map,
                                                          self.T, self.TB, self.K, self.J)
            ll += ll2; g_ell = g_ell + ge2; g_rho = g_rho + gr2; gPi = gPi + gPi2
            gm = np.concatenate([gnu, gpsi])
        # Pi = cumsum(pi): dPi_j/dpi_i = 1 for i<=j
        gpi = gpi + np.cumsum(gPi[::-1])[::-1]
        gp = self.M.T @ gpi
        g_th = p * (gp - (p * gp).sum())
        f = -ll
        g_z = self.Rb.T @ g_rho if self.rfun is None else Jr.T @ g_rho
        g = -np.concatenate([g_th, g_ell, g_z, gm])
        # penalties
        pen, gpen = self.penalty(th, ell, zr)
        if self.marg:
            xm = x[len(x) - self.np_m:]
            pen += 1e-6 * (xm ** 2).sum()
            gpen = np.concatenate([gpen, 2e-6 * xm])
        return f + pen, g + gpen

    def penalty(self, th, ell, rho):
        gth = np.zeros_like(th); gl = np.zeros_like(ell); gr = np.zeros_like(rho)
        pen = 0.0
        # incubation log-density roughness
        Qf = self.Pf @ th
        pen += th @ Qf
        gth += 2 * Qf
        # tiny ridge to fix level of th
        pen += 1e-6 * (th ** 2).sum(); gth += 2e-6 * th
        # log Lambda: second differences
        d2 = ell[2:] - 2 * ell[1:-1] + ell[:-2]
        pen += self.lam_l * (d2 ** 2).sum()
        gd = 2 * self.lam_l * d2
        gl[2:] += gd; gl[1:-1] -= 2 * gd; gl[:-2] += gd
        pen += 1e-6 * (ell ** 2).sum(); gl += 2e-6 * ell
        Qr = self.Pr @ rho
        pen += rho @ Qr
        gr += 2 * Qr
        return pen, np.concatenate([gth, gl, gr])

    def init(self):
        xc = (np.arange(self.B) + 0.5) * self.h
        th = -0.5 * ((np.log(xc) - np.log(5.0)) / 0.5) ** 2 - np.log(xc)
        ell = 0.15 * np.arange(self.ndays)
        rho = np.zeros(self.np_r) if not hasattr(self, 'rinit') else self.rinit.copy()
        ell = ell - ell.mean()
        x = np.concatenate([th, ell, rho])
        if self.marg:
            # initial nu, psi from margins
            nA = self.cAL.sum(1) + 0.5; nL = self.cAL.sum(0) + 0.5
            nu = np.log(nA) - ell[:self.TB + 1]
            psi = np.log(nL / nL.sum())
            x = np.concatenate([x, nu, psi])
        return x

    def fit(self, x0=None, maxiter=5000):
        x0 = self.init() if x0 is None else x0
        res = minimize(self.objective, x0, jac=True, method='L-BFGS-B',
                       options=dict(maxiter=maxiter, maxfun=maxiter * 2, ftol=1e-12, gtol=1e-7))
        self.res = res
        self.x = res.x
        return res

    def density(self, x=None):
        th, _, _ = self.unpack(self.x if x is None else x)
        e = np.exp(th - th.max()); return e / e.sum()

    def quantiles(self, qs=(0.5, 0.95), x=None):
        p = self.density(x)
        F = np.concatenate([[0], np.cumsum(p)])
        grid = np.arange(self.B + 1) * self.h
        return [float(np.interp(q, F, grid)) for q in qs]


def estimate(A, D, O, T, TB, **kw):
    import time
    t0 = time.time()
    m = Model(A, D, O, T, TB, **kw)
    res = m.fit(maxiter=15000)
    # restart L-BFGS from the solution until the objective stops improving
    for _ in range(3):
        if time.time() - t0 > 300:
            break
        f0 = res.fun
        res = m.fit(x0=res.x, maxiter=5000)
        if f0 - res.fun < 1e-4:
            break
    med, q95 = m.quantiles()
    return med, q95, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    import csv
    A, D, O = [], [], []
    with open(os.path.join(a.data_dir, 'cases.csv'), newline='') as f:
        for row in csv.DictReader(f):
            A.append(int(row['arrival'])); D.append(int(row['departure'])); O.append(int(row['onset']))
    with open(os.path.join(a.data_dir, 'study.json')) as f:
        st = json.load(f)
    T, TB = int(st['study_end_day']), int(st['last_departure_day'])
    A = np.asarray(A); D = np.asarray(D); O = np.asarray(O)
    keep = (D >= A) & (O >= A) & (O <= T) & (D <= TB)
    A, D, O = A[keep], D[keep], O[keep]
    try:
        med, q95, _ = estimate(A, D, O, T, TB)
        if not (np.isfinite(med) and np.isfinite(q95)):
            raise ValueError('non-finite estimate')
    except Exception as exc:  # fall back to a stiffer model rather than failing
        print('main fit failed (%r); using fallback' % (exc,), file=sys.stderr)
        med, q95, _ = estimate(A, D, O, T, TB, lam_ab=(0.0, 300.0))
    with open(a.output, 'w') as f:
        json.dump({'median': float(med), 'q95': float(q95)}, f)


if __name__ == '__main__':
    main()

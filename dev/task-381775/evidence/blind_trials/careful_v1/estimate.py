#!/usr/bin/env python3
"""Site-mean estimator for preferentially sampled geostatistical data.

Model (from the brief):
    F(x) = mu + S(x),  S ~ Matern(nu=1; sigma^2, phi)
    sample locations | S ~ Poisson process, log-intensity alpha + beta S(x) + gamma d(x)
    Y_i = F(x_i) + N(0, tau^2)

Method: joint (shared-latent-field) likelihood of locations and measurements, as in
Diggle, Menezes & Su (2010).
  * S lives on a regular lattice that extends beyond the site (Neumann boundary far away), as
    the GMRF of the SPDE (kappa^2 - Laplacian) S = W, i.e. the Matern nu = 1 field
    (Lindgren, Rue & Lindstrom 2011), normalised to the exact lattice marginal variance.
    S at sample points = bilinear interpolation; the Poisson-process integral uses trapezoid
    weights on the lattice nodes inside the site.
  * mu, alpha, gamma are latent with vague Gaussian priors; theta = (log sigma, log phi,
    log tau, beta) maximises the Laplace-approximated marginal likelihood (coarse-lattice
    multistart, then Nelder-Mead on the final lattice, spacing chosen from phi).
  * Sub-grid correction: preferential sampling also selects the part of S(x_i) that the
    lattice interpolant cannot represent; measurements are shifted by KAPPA * beta * v_i
    (v_i = sub-grid variance at x_i; KAPPA calibrated by simulation).
  * Output = posterior mean of mu + (1/100) int_site S(x) dx: Laplace mode plus a third-order
    (skewness) correction (checked against HMC), averaged over theta with a central
    composite design (INLA-style) when time allows.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import math
import sys

import numpy as np
import pandas as pd
import scipy.linalg as sl
import scipy.sparse as sp
from scipy import integrate, optimize
from scipy.linalg import lapack
import time

SITE = 10.0


# ----------------------------------------------------------------------------- geometry
def dist_to_roads(pts, roads):
    """Distance from each point (n,2) to the nearest road segment."""
    d = np.full(len(pts), np.inf)
    for _, r in roads.groupby("road_id"):
        r = r.sort_values("vertex")
        v = r[["x_km", "y_km"]].to_numpy(float)
        for k in range(len(v) - 1):
            a, b = v[k], v[k + 1]
            ab = b - a
            L2 = float(ab @ ab)
            if L2 <= 0:
                t = np.zeros(len(pts))
            else:
                t = np.clip(((pts - a) @ ab) / L2, 0.0, 1.0)
            proj = a + t[:, None] * ab
            d = np.minimum(d, np.sqrt(((pts - proj) ** 2).sum(1)))
    if not np.all(np.isfinite(d)):  # no usable road: the road term is then irrelevant
        d = np.zeros(len(pts))
    return d


# ----------------------------------------------------------------------------- lattice
_IA_CACHE = {}


def lattice_var_factor(a):
    """I(a) = (2 pi)^-2 int int dw / (a^2 + 4 sin^2(w1/2) + 4 sin^2(w2/2))^2 on [-pi,pi]^2.

    Marginal variance of the lattice field with precision (a^2 + G)^2 is I(a).
    """
    key = round(float(a), 10)
    if key in _IA_CACHE:
        return _IA_CACHE[key]
    a2 = a * a

    def f(w):
        p = a2 + 4.0 * math.sin(w / 2) ** 2 + 2.0
        return p / (p * p - 4.0) ** 1.5

    val, _ = integrate.quad(f, 0.0, math.pi, points=[min(a, 1.0)], limit=200,
                            epsabs=0, epsrel=1e-10)
    res = val / math.pi  # (1/(2pi)) * 2 * int_0^pi
    _IA_CACHE[key] = res
    return res


_RHO_CACHE = {}


def lattice_corr(a):
    """Correlations of the infinite-lattice field (precision ~ (a^2 + G)^2) at lags (1,0), (1,1).

    Uses int cos(n w)/(p - 2 cos w)^2 dw = 2 pi r^n (n/s^2 + p/s^3), s = sqrt(p^2-4),
    r = (p - s)/2, for the inner integral."""
    key = round(float(a), 10)
    if key in _RHO_CACHE:
        return _RHO_CACHE[key]
    a2 = a * a

    def inner(w, n):
        p = a2 + 4.0 * math.sin(w / 2) ** 2 + 2.0
        s = math.sqrt(p * p - 4.0)
        r = (p - s) / 2
        return r ** n * (n / s ** 2 + p / s ** 3)

    kw = dict(points=[min(a, 1.0)], limit=200, epsabs=0, epsrel=1e-10)
    c00 = integrate.quad(lambda w: inner(w, 0), 0.0, math.pi, **kw)[0]
    c10 = integrate.quad(lambda w: math.cos(w) * inner(w, 0), 0.0, math.pi, **kw)[0]
    c11 = integrate.quad(lambda w: math.cos(w) * inner(w, 1), 0.0, math.pi, **kw)[0]
    res = (c10 / c00, c11 / c00)
    _RHO_CACHE[key] = res
    return res


def sparse_to_upper_band(Msp, b):
    N = Msp.shape[0]
    ab = np.zeros((b + 1, N))
    C = Msp.tocoo()
    off = C.col - C.row
    keep = (off >= 0) & (off <= b)
    if np.any(np.abs(off) > b):
        raise ValueError("matrix exceeds band")
    np.add.at(ab, (b - off[keep], C.col[keep]), C.data[keep])
    return ab


class Lattice:
    def __init__(self, h, margin):
        self.h = h
        self.margin = margin
        n = int(round((SITE + 2 * margin) / h)) + 1
        self.n = n
        self.N = n * n
        self.coords1 = -margin + h * np.arange(n)
        e = np.ones(n)
        L1 = sp.diags([-e[:-1], 2 * e, -e[:-1]], [-1, 0, 1]).tolil()
        L1[0, 0] = 1
        L1[-1, -1] = 1
        L1 = L1.tocsr()
        I1 = sp.identity(n, format="csr")
        G = (sp.kron(I1, L1) + sp.kron(L1, I1)).tocsr()  # index = iy*n + ix
        self.b = 2 * n
        self.G_b = sparse_to_upper_band(G, self.b)
        self.G2_b = sparse_to_upper_band((G @ G).tocsr(), self.b)
        lam1 = 2 - 2 * np.cos(np.pi * np.arange(n) / n)
        self.lam = (lam1[:, None] + lam1[None, :]).ravel()
        # integration nodes inside the site (trapezoid weights)
        X, Y = np.meshgrid(self.coords1, self.coords1)  # X[iy, ix]
        X = X.ravel()
        Y = Y.ravel()
        tol = 1e-9
        inside = (X > -tol) & (X < SITE + tol) & (Y > -tol) & (Y < SITE + tol)
        wx = np.where((np.abs(X) < tol) | (np.abs(X - SITE) < tol), 0.5, 1.0)
        wy = np.where((np.abs(Y) < tol) | (np.abs(Y - SITE) < tol), 0.5, 1.0)
        self.int_idx = np.nonzero(inside)[0]
        self.int_w = (h * h * wx * wy)[inside]
        self.int_xy = np.column_stack([X[inside], Y[inside]])

    def interp_matrix(self, pts):
        h, n = self.h, self.n
        fx = (pts[:, 0] + self.margin) / h
        fy = (pts[:, 1] + self.margin) / h
        ix = np.clip(np.floor(fx).astype(int), 0, n - 2)
        iy = np.clip(np.floor(fy).astype(int), 0, n - 2)
        tx = fx - ix
        ty = fy - iy
        rows = np.repeat(np.arange(len(pts)), 4)
        cols = np.column_stack([iy * n + ix, iy * n + ix + 1, (iy + 1) * n + ix,
                                (iy + 1) * n + ix + 1]).ravel()
        vals = np.column_stack([(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty,
                                tx * ty]).ravel()
        self.last_w4 = np.column_stack([(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty])
        return sp.csr_matrix((vals, (rows, cols)), shape=(len(pts), self.N))


# ----------------------------------------------------------------------------- model
class Model:
    EPS = 1e-4  # prior precision of mu, alpha, gamma
    KAPPA = 0.6  # selection shift = KAPPA * beta * v_sub (calibrated by simulation)
    KAPPA_VAR = 0.0  # extra noise variance = KAPPA_VAR * v_sub
    TOL = 1e-8
    nchol = 0

    def __init__(self, pts, y, roads, h=0.2, margin=3.0, subgrid=True):
        self.lat = lat = Lattice(h, margin)
        self.y = y
        self.n = len(y)
        self.subgrid = subgrid
        self.A = lat.interp_matrix(pts)
        w4 = lat.last_w4
        # sums of weight products for the variance of the bilinear interpolant
        self.w_sq = (w4 ** 2).sum(1)
        self.w_adj = 2 * (w4[:, 0] * w4[:, 1] + w4[:, 2] * w4[:, 3]
                          + w4[:, 0] * w4[:, 2] + w4[:, 1] * w4[:, 3])
        self.w_diag = 2 * (w4[:, 0] * w4[:, 3] + w4[:, 1] * w4[:, 2])
        self.d_pts = dist_to_roads(pts, roads)
        self.d_int = dist_to_roads(lat.int_xy, roads)
        self.At1 = np.asarray(self.A.sum(0)).ravel()
        self.sum_d = self.d_pts.sum()
        self.z = None

    def subgrid_var(self, sigma, phi):
        """Variance of S(x_i) not represented by the bilinear lattice interpolant."""
        if not self.subgrid:
            return np.zeros(self.n)
        r10, r11 = lattice_corr(self.lat.h / phi)
        v = sigma ** 2 * (1.0 - (self.w_sq + r10 * self.w_adj + r11 * self.w_diag))
        return np.maximum(v, 0.0)

    def unpack(self, theta):
        ls, lp, lt, beta = theta
        return math.exp(ls), math.exp(lp), math.exp(lt), beta

    def prior_band(self, sigma, phi):
        lat = self.lat
        a = lat.h / phi
        a2 = a * a
        c = lattice_var_factor(a) / sigma ** 2
        Qb = c * (2 * a2 * lat.G_b + lat.G2_b)
        Qb[-1] += c * a2 * a2
        logdetQ = lat.N * math.log(c) + 2.0 * np.log(a2 + lat.lam).sum()
        return Qb, c, a2, logdetQ

    def Qmul(self, S, c, a2):
        """Q S with Q = c (a^2 I + G)^2 using the banded G."""
        GS = self._Gmul(S)
        MS = a2 * S + GS
        return c * (a2 * MS + self._Gmul(MS))

    def _Gmul(self, v):
        n = self.lat.n
        V = v.reshape(n, n)
        out = np.zeros_like(V)
        dx = V[:, 1:] - V[:, :-1]
        out[:, 1:] += dx
        out[:, :-1] -= dx
        dy = V[1:, :] - V[:-1, :]
        out[1:, :] += dy
        out[:-1, :] -= dy
        return out.ravel()

    def fit_latent(self, theta, z0=None, maxit=60):
        """Posterior mode of z = (S, mu, alpha, gamma) for given theta; returns Laplace logLik."""
        prev_z, prev_last = self.z, getattr(self, "_last", None)
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                ll, z = self._fit_latent(theta, z0, maxit)
            if not np.isfinite(ll) or z is None or not np.all(np.isfinite(z[0])):
                raise ValueError("non-finite")
            return ll, z
        except (np.linalg.LinAlgError, ValueError, FloatingPointError, OverflowError) as exc:
            self.last_error = (np.asarray(theta).tolist(), repr(exc))
            self.z, self._last = prev_z, prev_last
            return -np.inf, None

    def _fit_latent(self, theta, z0=None, maxit=60):
        sigma, phi, tau, beta = self.unpack(theta)
        lat = self.lat
        Qb, c, a2, logdetQ = self.prior_band(sigma, phi)
        y, A, n = self.y, self.A, self.n
        idx, w, dI = lat.int_idx, lat.int_w, self.d_int
        vsub = self.subgrid_var(sigma, phi)
        prec = 1.0 / (tau ** 2 + self.KAPPA_VAR * vsub)
        ysh = y - self.KAPPA * beta * vsub  # preferential selection of the sub-grid component
        AtPA_b = sparse_to_upper_band((A.T @ sp.diags(prec) @ A).tocsr(), lat.b)
        AtP = A.T @ prec
        sprec = prec.sum()
        eps = self.EPS
        if z0 is None:
            S = np.zeros(lat.N)
            bvec = np.array([y.mean(), math.log(n / SITE ** 2), 0.0])
        else:
            S = z0[0].copy()
            bvec = z0[1].copy()

        def fobj(S, bvec):
            mu, al, ga = bvec
            r = ysh - mu - A @ S
            eta = al + beta * S[idx] + ga * dI
            if eta.max() > 50:
                return np.inf
            val = (0.5 * S @ self.Qmul(S, c, a2) + 0.5 * eps * bvec @ bvec
                   + 0.5 * r @ (prec * r)
                   - (n * al + beta * self.At1 @ S + ga * self.sum_d)
                   + w @ np.exp(eta))
            return val

        f = fobj(S, bvec)
        if not np.isfinite(f):
            S = np.zeros(lat.N)
            bvec = np.array([y.mean(), math.log(n / SITE ** 2), 0.0])
            f = fobj(S, bvec)
        converged = False
        for it in range(maxit):
            mu, al, ga = bvec
            r = ysh - mu - A @ S
            eta = al + beta * S[idx] + ga * dI
            lam = w * np.exp(eta)
            # gradient of the negative log posterior
            gS = self.Qmul(S, c, a2) - (A.T @ (prec * r)) - beta * self.At1
            gS[idx] += beta * lam
            gb = np.array([eps * mu - (prec * r).sum(),
                           eps * al - n + lam.sum(),
                           eps * ga - self.sum_d + lam @ dI])
            # Hessian: banded S-block plus 3 dense fixed-effect columns (Schur complement)
            Hb = Qb + AtPA_b
            Hb[-1, idx] += beta * beta * lam
            try:
                cf = sl.cholesky_banded(Hb, lower=False, check_finite=False)
            except np.linalg.LinAlgError:
                return -np.inf, None
            HSb = np.zeros((lat.N, 3))
            HSb[:, 0] = AtP
            HSb[idx, 1] = beta * lam
            HSb[idx, 2] = beta * lam * dI
            Hbb = np.array([[sprec + eps, 0, 0],
                            [0, lam.sum() + eps, lam @ dI],
                            [0, lam @ dI, lam @ (dI * dI) + eps]])
            rhs = np.column_stack([gS, HSb])
            sol = sl.cho_solve_banded((cf, False), rhs, check_finite=False)
            Xg, X = sol[:, 0], sol[:, 1:]
            Sch = Hbb - HSb.T @ X
            db = np.linalg.solve(Sch, -gb + HSb.T @ Xg)
            dS = -Xg - X @ db
            dec = -(gS @ dS + gb @ db)  # squared Newton decrement
            if dec < self.TOL:
                converged = True
                break
            step = 1.0
            for _ in range(30):
                Sn = S + step * dS
                bn = bvec + step * db
                fn = fobj(Sn, bn)
                if fn <= f - 1e-4 * step * dec:
                    break
                step *= 0.5
            else:
                break
            S, bvec, f = Sn, bn, fn
        logdetH = 2.0 * np.log(cf[-1]).sum() + np.linalg.slogdet(Sch)[1]
        # one more (cheap) half-Newton correction of f: f(mode) ~ f - dec/2
        f_mode = f - 0.5 * max(dec, 0.0)
        # (the per-point factors exp(beta^2 v_i / 2) of the sub-grid tilting cancel, on average,
        #  against the cell-average factor in the intensity integral, which alpha absorbs)
        ll = -f_mode + 0.5 * logdetQ - 0.5 * logdetH + 0.5 * np.log(prec).sum()
        self.z = (S + dS, bvec + db) if converged else (S, bvec)
        self._last = dict(cf=cf, X=X, Sch=Sch, HSb=HSb, conv=converged, it=it)
        self.nchol += it + 1
        return ll, self.z

    def target_var(self):
        """Laplace posterior variance of mu + site-average of S (at the last mode)."""
        L = self._last
        lat = self.lat
        cS = np.zeros(lat.N)
        cS[lat.int_idx] = lat.int_w / SITE ** 2
        cb = np.array([1.0, 0.0, 0.0])
        u = sl.cho_solve_banded((L["cf"], False), cS, check_finite=False)
        vb = np.linalg.solve(L["Sch"], cb - L["HSb"].T @ u)
        vS = u - L["X"] @ vb
        return float(cS @ vS + cb @ vb)

    def corrected_target(self, theta, K=200, rng=None):
        """Posterior mean of the target at the last mode, with the third-order
        (skewness) correction  E[z] ~ z* - 1/2 H^{-1} sum_j lam_j Var(eta_j) l_j."""
        if rng is None:
            rng = np.random.default_rng(12345)
        beta = theta[3]
        L = self._last
        lat = self.lat
        N = lat.N
        U = L["cf"]
        R = np.linalg.cholesky(L["Sch"])
        X = L["X"]
        S, bv = self.z
        idx, w, dI = lat.int_idx, lat.int_w, self.d_int
        lam = w * np.exp(bv[1] + beta * S[idx] + bv[2] * dI)
        # draws dz ~ N(0, H^{-1}) to estimate Var(eta_j)
        ub = rng.standard_normal((3, K))
        zb = sl.solve_triangular(R.T, ub, lower=False)
        uS = rng.standard_normal((N, K))
        x, info = lapack.dtbtrs(U, uS, uplo="U", trans="N", diag="N")
        zS = x - X @ zb
        de = zb[1][None, :] + beta * zS[idx] + dI[:, None] * zb[2][None, :]
        v = (de ** 2).mean(1)
        gS = np.zeros(N)
        gS[idx] = beta * lam * v
        gb = np.array([0.0, (lam * v).sum(), (lam * v * dI).sum()])
        # delta = -1/2 H^{-1} g  (block solve)
        u = sl.cho_solve_banded((U, False), gS, check_finite=False)
        db = np.linalg.solve(L["Sch"], gb - L["HSb"].T @ u)
        dS = u - X @ db
        dS *= -0.5
        db *= -0.5
        t0 = self.target(self.z)
        return t0 + (dS[idx] @ w) / SITE ** 2 + db[0], t0

    def target(self, z):
        S, bvec = z
        lat = self.lat
        return bvec[0] + lat.int_w @ S[lat.int_idx] / SITE ** 2


# ----------------------------------------------------------------------------- fitting
def initial_theta(pts, y):
    tau0 = max(0.05, math.sqrt(max(np.var(y) * 0.1, 1e-3)))
    sig0 = math.sqrt(max(np.var(y) - tau0 ** 2, 0.05))
    return np.array([math.log(sig0), math.log(1.0), math.log(tau0), 0.0])


class _StopFit(Exception):
    pass


def fit_site(pts, y, roads, h=0.2, margin=3.0, theta0=None, verbose=False,
             xatol=2e-3, fatol=2e-4, simplex_step=(0.25, 0.35, 0.25, 0.4), stop_at=None,
             maxfev=800):
    """Maximise the Laplace marginal likelihood over theta = (log sigma, log phi, log tau, beta)
    by Nelder-Mead.  If the wall clock passes stop_at, the best point so far is used."""
    model = Model(pts, y, roads, h=h, margin=margin)
    if theta0 is None:
        theta0 = initial_theta(pts, y)
    cache = {}

    def negll(theta):
        theta = np.asarray(theta, float)
        key = tuple(np.round(theta, 12))
        if key in cache:
            return cache[key][0]
        if stop_at is not None and time.time() > stop_at and cache:
            raise _StopFit()
        if theta[1] < math.log(0.05) or theta[1] > math.log(20) or theta[2] < math.log(1e-3)                 or theta[0] > math.log(20) or abs(theta[3]) > 20:
            return 1e10
        ll, z = model.fit_latent(theta, z0=model.z)
        v = -ll if np.isfinite(ll) else 1e10
        cache[key] = (v, theta)
        if verbose:
            print(np.round(theta, 4), round(-v, 4), flush=True)
        return v

    simplex = np.vstack([theta0, theta0 + np.diag(simplex_step)])
    try:
        res = optimize.minimize(negll, theta0, method="Nelder-Mead",
                                options=dict(xatol=xatol, fatol=fatol, maxfev=maxfev,
                                             initial_simplex=simplex))
        theta = res.x
    except _StopFit:
        res = None
        theta = min(cache.values(), key=lambda t: t[0])[1]
    ll, z = model.fit_latent(theta, z0=model.z)
    if not np.isfinite(ll):
        theta = min(cache.values(), key=lambda t: t[0])[1]
        ll, z = model.fit_latent(theta)
    model.nfev = len(cache)
    model.stopped = res is None
    return model, theta, ll, z, res


def fit_multistart(pts, y, roads, verbose=False, stop_at=None):
    """Coarse-lattice multi-start search for the basin of the global maximum."""
    th0 = initial_theta(pts, y)
    best = None
    starts = []
    for lphi, beta in ((1.5, 1.5), (0.5, 0.3), (4.0, 0.3), (0.5, 1.5), (1.5, 0.3), (4.0, 1.5)):
        t = th0.copy()
        t[1] = math.log(lphi)
        t[3] = beta
        starts.append(t)
    for t in starts:
        if stop_at is not None and best is not None and time.time() > stop_at:
            break
        model, theta, ll, z, res = fit_site(pts, y, roads, h=0.5, margin=3.0, theta0=t,
                                            xatol=1e-2, fatol=1e-3, stop_at=stop_at)
        if verbose:
            print("start", np.round(t, 2), "->", np.round(theta, 3), round(ll, 3),
                  model.nfev, file=sys.stderr, flush=True)
        if np.isfinite(ll) and (best is None or ll > best[1]):
            best = (theta, ll)
    if best is None:
        return th0
    return best[0]


def grid_for(phi):
    """Lattice spacing (h/phi <= ~1/3) and margin (~2.5 phi)."""
    if phi >= 0.6:
        h = 0.2
    elif phi >= 0.35:
        h = 0.125
    else:
        h = 0.1
    margin = min(max(2.5 * phi, 1.5), 5.0)
    margin = math.ceil(margin / h - 1e-9) * h
    return h, margin


CCD_F0 = 1.1


def ccd_design(d):
    """Central composite design on the sphere of radius F0*sqrt(d) (Rue et al. 2009)."""
    r = CCD_F0 * math.sqrt(d)
    pts = [np.zeros(d)]
    for i in range(d):
        for sgn in (1, -1):
            e = np.zeros(d)
            e[i] = sgn * r
            pts.append(e)
    import itertools
    for signs in itertools.product((1, -1), repeat=d):
        pts.append(np.array(signs, float) * r / math.sqrt(d))
    pts = np.array(pts)
    npnt = len(pts) - 1
    w = np.full(len(pts), 1.0 / (npnt * CCD_F0 ** 2))
    w[0] = 1.0 - 1.0 / CCD_F0 ** 2
    return pts, w


def numerical_hessian(fun, x0, f0, step):
    d = len(x0)
    H = np.zeros((d, d))
    fp = np.zeros(d)
    fm = np.zeros(d)
    for i in range(d):
        e = np.zeros(d)
        e[i] = step[i]
        fp[i] = fun(x0 + e)
        fm[i] = fun(x0 - e)
        H[i, i] = (fp[i] - 2 * f0 + fm[i]) / step[i] ** 2
    for i in range(d):
        for j in range(i + 1, d):
            ei = np.zeros(d)
            ei[i] = step[i]
            ej = np.zeros(d)
            ej[j] = step[j]
            fpp = fun(x0 + ei + ej)
            fmm = fun(x0 - ei - ej)
            # H_ij from f(x+ei+ej) and f(x-ei-ej)
            H[i, j] = H[j, i] = ((fpp + fmm - 2 * f0) / (step[i] * step[j])
                                 - H[i, i] * step[i] / step[j]
                                 - H[j, j] * step[j] / step[i]) / 2
    return H


class _OutOfTime(Exception):
    pass


def estimate_site(pts, y, roads, h=0.2, margin=3.0, verbose=False, K=200, deadline=None,
                  integrate_theta=True, adaptive=False, report=None):
    """Returns a dict; out['estimate'] is the posterior mean of the site mean.

    report(value) is called with each successively better estimate (so that a usable answer
    is on disk even if the run is interrupted)."""
    t_start = time.time()

    def elapsed():
        return time.time() - t_start

    dl = deadline if deadline is not None else 1e9
    if adaptive:
        thA = fit_multistart(pts, y, roads, verbose=verbose, stop_at=t_start + 0.2 * dl)
        h, margin = grid_for(math.exp(thA[1]))
        if verbose:
            print("coarse", thA, "grid", h, margin, elapsed(), file=sys.stderr)
        model, theta, ll, z, res = fit_site(pts, y, roads, h=h, margin=margin, theta0=thA,
                                            simplex_step=(0.08, 0.1, 0.08, 0.1),
                                            stop_at=t_start + 0.7 * dl)
    else:
        model, theta, ll, z, res = fit_site(pts, y, roads, h=h, margin=margin, verbose=verbose,
                                            stop_at=t_start + 0.7 * dl)
    out = dict(theta=theta.tolist(), ll=float(ll), b=z[1].tolist(), nfev=model.nfev,
               h=h, margin=margin, t_fit=elapsed())
    t_corr, t_mode = model.corrected_target(theta, K=K)
    out["mode"] = float(t_mode)
    out["plugin"] = float(t_corr)
    out["sd_given_theta"] = model.target_var() ** 0.5
    out["estimate"] = float(t_corr)
    out["ccd"] = float("nan")
    out["ccd_sd_theta"] = float("nan")
    if report is not None:
        report(out["estimate"])
    zstar = (z[0].copy(), z[1].copy())
    if not integrate_theta:
        return out
    t_plugin = elapsed()
    # cost of one latent fit near the optimum, to decide whether theta integration fits in time
    t0 = time.time()
    model.fit_latent(theta + np.array([0.01, 0.01, 0.01, 0.01]), z0=zstar)
    t_eval = time.time() - t0
    t0 = time.time()
    model.corrected_target(theta, K=K)
    t_corr_eval = time.time() - t0
    model.fit_latent(theta, z0=zstar)
    projected = 56 * t_eval + 24 * t_corr_eval
    out["t_eval"] = t_eval
    out["projected_ccd"] = projected
    if deadline is not None and elapsed() + 1.3 * projected > deadline:
        out["time"] = elapsed()
        out["ccd_status"] = "skipped (time)"
        return out

    def negll(th):
        if deadline is not None and elapsed() > deadline:
            raise _OutOfTime()
        llv, _ = model.fit_latent(np.asarray(th, float), z0=zstar)
        return -llv

    try:
        step = np.array([0.05, 0.05, 0.05, 0.05])
        Hm = numerical_hessian(negll, theta, -ll, step)
        evals, evecs = np.linalg.eigh(Hm)
        if verbose:
            print("hessian eig", evals, file=sys.stderr)
        evals = np.maximum(evals, 1.0)  # posterior sd at most 1 in any direction
        Tm = evecs / np.sqrt(evals)[None, :]
        design, dw = ccd_design(4)
        lws, ts, tms = [], [], []
        for k, zk in enumerate(design):
            if k == 0:
                llk, tk, tmk = ll, t_corr, t_mode
            else:
                thk = theta + Tm @ zk
                llk = -negll(thk)
                if not np.isfinite(llk):
                    continue
                tk, tmk = model.corrected_target(thk, K=K)
            lws.append(math.log(dw[k]) + (llk - ll) + 0.5 * zk @ zk)
            ts.append(tk)
            tms.append(tmk)
    except _OutOfTime:
        out["time"] = elapsed()
        out["ccd_status"] = "out of time"
        return out
    lws = np.array(lws)
    wts = np.exp(lws - lws.max())
    wts /= wts.sum()
    ts = np.array(ts)
    out["ccd"] = float(wts @ ts)
    out["ccd_mode"] = float(wts @ np.array(tms))
    out["ccd_sd_theta"] = float(np.sqrt(wts @ (ts - wts @ ts) ** 2))
    out["ccd_n"] = len(ts)
    out["ccd_wmax"] = float(wts.max())
    out["hess_eig"] = evals.tolist()
    if len(ts) >= 20 and np.isfinite(out["ccd"]):
        out["estimate"] = out["ccd"]
    if report is not None:
        report(out["estimate"])
    out["time"] = elapsed()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    smp = pd.read_csv(os.path.join(args.data_dir, "samples.csv"))
    roads = pd.read_csv(os.path.join(args.data_dir, "roads.csv"))
    pts = smp[["x_km", "y_km"]].to_numpy(float)
    y = smp["log_conc"].to_numpy(float)
    ok = np.isfinite(pts).all(1) & np.isfinite(y)
    pts, y = pts[ok], y[ok]

    def report(value):
        value = float(value)
        if not math.isfinite(value):
            return
        tmp = args.output + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({"site_mean": value}, fh)
        os.replace(tmp, args.output)

    try:
        out = estimate_site(pts, y, roads, verbose=args.verbose, deadline=400.0,
                            adaptive=True, report=report)
    except Exception as exc:  # fall back to the fixed-grid fit without theta integration
        if args.verbose:
            print("adaptive fit failed:", repr(exc), file=sys.stderr)
        out = estimate_site(pts, y, roads, h=0.25, margin=3.0, verbose=args.verbose,
                            integrate_theta=False, report=report)
    if args.verbose:
        print(json.dumps(out), file=sys.stderr)
    report(out["estimate"])


if __name__ == "__main__":
    main()

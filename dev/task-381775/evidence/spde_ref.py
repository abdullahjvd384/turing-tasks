"""Sparse SPDE (GMRF) reference for the preferentially sampled Matern(1) field.

Field: S solves (kappa^2 - Laplacian) S = W / tau_s on a regular grid of spacing h covering the site plus a
buffer (Neumann boundary), kappa = 1/phi; Matern smoothness 1 in 2-D is the exact SPDE case
(Lindgren, Rue & Lindstrom 2011). Precision Q = c * K'K with K = kappa^2 I + L (L = 5-point -Laplacian),
c chosen so the marginal variance at the site centre equals sig2.
Values: Y_i = mu + (A s)_i + eps, A = bilinear interpolation. Sampling intensity at nodes inside the site:
exp(alpha + beta s_j + gamma d_j); the point-process integral by node quadrature (weights = area per node).
Latent w = (s, mu, alpha, gamma); Laplace approximation; hyperparameters (log sig2, log phi, log tau, beta).
Targets from draws of the Gaussian (Laplace) posterior.
"""
import os
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-381775" / "solution"))
import estimate as E  # noqa: E402

SITE = 10.0


def subgrid_var_fraction(phi, h, nsub=5):
    """average over points x in a grid cell of Var(S(x) | S at the 4 x 4 surrounding nodes) / sig2 for the
    unit-variance Matern(1) field: the part of S(x) a node-based latent field cannot represent."""
    nodes = np.array([(i * h, j * h) for i in range(-1, 3) for j in range(-1, 3)])
    Dn = np.sqrt(((nodes[:, None, :] - nodes[None, :, :]) ** 2).sum(-1))
    Cn = E.matern1(Dn, 1.0, phi) + 1e-10 * np.eye(len(nodes))
    Ci = np.linalg.inv(Cn)
    tot = 0.0
    for a in (np.arange(nsub) + 0.5) / nsub:
        for b in (np.arange(nsub) + 0.5) / nsub:
            c = E.matern1(np.hypot(nodes[:, 0] - a * h, nodes[:, 1] - b * h), 1.0, phi)
            tot += 1.0 - c @ Ci @ c
    return tot / nsub ** 2


class SPDEModel:
    def __init__(self, x, y, v, roads, h=0.125, buf=1.5):
        self.h = h
        lo, hi = -buf, SITE + buf
        n1 = int(round((hi - lo) / h)) + 1
        self.n1 = n1
        g = lo + h * np.arange(n1)
        self.g = g
        N = n1 * n1
        self.N = N
        # 5-point Neumann Laplacian (L = -Delta), separable: L = (T x I + I x T) / h^2
        T = sp.diags([np.r_[1.0, 2.0 * np.ones(n1 - 2), 1.0], -np.ones(n1 - 1), -np.ones(n1 - 1)], [0, -1, 1])
        I1 = sp.identity(n1)
        self.L = ((sp.kron(T, I1) + sp.kron(I1, T)) / h ** 2).tocsc()
        self.eigT = 2.0 - 2.0 * np.cos(np.pi * np.arange(n1) / n1)            # eigenvalues of T (Neumann)
        # bilinear interpolation of node values to the samples
        fx, fy = (x - lo) / h, (y - lo) / h
        ix, iy = np.clip(fx.astype(int), 0, n1 - 2), np.clip(fy.astype(int), 0, n1 - 2)
        tx, ty = fx - ix, fy - iy
        rows = np.repeat(np.arange(x.size), 4)
        cols = np.c_[ix * n1 + iy, (ix + 1) * n1 + iy, ix * n1 + iy + 1, (ix + 1) * n1 + iy + 1].ravel()
        vals = np.c_[(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty].ravel()
        self.A = sp.csr_matrix((vals, (rows, cols)), shape=(x.size, N))
        self.AtA = (self.A.T @ self.A).tocsc()
        self.At1 = np.asarray(self.A.sum(0)).ravel()
        self.Aty = self.A.T @ v
        self.v, self.n = v, v.size
        # quadrature weights of nodes inside the site (trapezoid on the boundary)
        wx = np.where((g >= -1e-9) & (g <= SITE + 1e-9), h, 0.0)
        wx[np.isclose(g, 0.0)] = h / 2
        wx[np.isclose(g, SITE)] = h / 2
        self.qw = np.outer(wx, wx).ravel()
        self.inside = self.qw > 0
        P = np.c_[np.repeat(g, n1), np.tile(g, n1)]
        self.d = E.road_distance(P, roads) if roads else np.zeros(N)
        self.dpts = E.road_distance(np.c_[x, y], roads) if roads else np.zeros(x.size)
        self.has_g = bool(roads)
        self.centre = (int(np.argmin(np.abs(g - SITE / 2)))) * n1 + int(np.argmin(np.abs(g - SITE / 2)))
        self.s = np.zeros(N)
        self.off = 0.0
        self._vsub = {}
        self.fe = np.array([v.mean(), np.log(x.size / SITE ** 2), 0.0])
        self._qcache = {}

    def prior(self, s2, phi):
        key = phi
        if key not in self._qcache:
            k2 = 1.0 / phi ** 2
            K = (k2 * sp.identity(self.N) + self.L).tocsc()
            KtK = (K.T @ K).tocsc()
            # marginal variance at the site centre for c = 1: solve KtK z = e_c
            e = np.zeros(self.N)
            e[self.centre] = 1.0
            var1 = spla.spsolve(KtK, e)[self.centre]
            # log det(K) exactly from the separable Neumann eigenvalues
            lam = (self.eigT[:, None] + self.eigT[None, :]) / self.h ** 2
            logdetK = np.log(k2 + lam).sum()
            self._qcache = {key: (KtK, var1, logdetK)}
        KtK, var1, logdetK = self._qcache[key]
        c = var1 / s2                                   # so that Var(S_centre) = s2
        return c * KtK, self.N * np.log(c) + 2.0 * logdetK

    def _f(self, s, fe, Q, beta, tau):
        mu, al, ga = fe
        lin = al + beta * s + ga * self.d
        e = self.qw * np.exp(np.minimum(lin, 50.0))
        As = self.A @ s
        r = self.v - mu - self.off - As
        pp = (al * self.n + beta * As.sum() + ga * self.dpts.sum()) - e[self.inside].sum()
        return -0.5 * s @ (Q @ s) + pp - 0.5 * (r @ r) / tau ** 2 - self.n * np.log(tau), e, r

    def set_offset(self, s2, phi, beta):
        """selection shift of a sample's field value above its node interpolation (size bias):
        beta * Var(S(x) | nodes)."""
        if phi not in self._vsub:
            self._vsub = {phi: subgrid_var_fraction(phi, self.h)}
        self.off = beta * s2 * self._vsub[phi]

    def mode(self, th, iters=50):
        s2, phi, tau, beta = np.exp(th[0]), np.exp(th[1]), np.exp(th[2]), th[3]
        Q, logdetQ = self.prior(s2, phi)
        self.set_offset(s2, phi, beta)
        s, fe = self.s.copy(), self.fe.copy()
        if not self.has_g:
            fe[2] = 0.0
        f, e, r = self._f(s, fe, Q, beta, tau)
        for _ in range(iters):
            # gradient
            gs = -(Q @ s) + beta * self.At1 - beta * e + self.A.T @ r / tau ** 2
            gmu = r.sum() / tau ** 2
            gal = self.n - e.sum()
            gga = self.dpts.sum() - (e * self.d).sum() if self.has_g else 0.0
            # negative Hessian blocks
            Hss = (Q + sp.diags(beta ** 2 * e) + self.AtA / tau ** 2).tocsc()
            B = np.c_[self.At1 / tau ** 2, beta * e, beta * e * self.d]     # s x (mu, alpha, gamma)
            C = np.array([[self.n / tau ** 2, 0.0, 0.0],
                          [0.0, e.sum(), (e * self.d).sum()],
                          [0.0, (e * self.d).sum(), (e * self.d ** 2).sum()]])
            if not self.has_g:
                B, C = B[:, :2], C[:2, :2]
                gfe = np.array([gmu, gal])
            else:
                gfe = np.array([gmu, gal, gga])
            lu = spla.splu(Hss)
            HiB = lu.solve(B)
            Hig = lu.solve(gs)
            S = C - B.T @ HiB + 1e-8 * np.eye(C.shape[0])  # Schur complement (+ tiny ridge)
            dfe = np.linalg.solve(S, gfe - B.T @ Hig)
            ds = Hig - HiB @ dfe
            t = 1.0
            fe_full = lambda d_: np.r_[d_, 0.0] if not self.has_g else d_
            while t > 1e-8:
                s_n, fe_n = s + t * ds, fe + t * fe_full(dfe)
                fn, en, rn = self._f(s_n, fe_n, Q, beta, tau)
                if fn >= f - 1e-10:
                    break
                t *= 0.5
            s, fe, f, e, r = s_n, fe_n, fn, en, rn
            if max(np.max(np.abs(t * ds)), np.max(np.abs(t * dfe))) < 1e-7:
                break
        # log det of the full negative Hessian at the mode
        Hss = (Q + sp.diags(beta ** 2 * e) + self.AtA / tau ** 2).tocsc()
        lu = spla.splu(Hss)
        B = np.c_[self.At1 / tau ** 2, beta * e, beta * e * self.d]
        C = np.array([[self.n / tau ** 2, 0.0, 0.0],
                      [0.0, e.sum(), (e * self.d).sum()],
                      [0.0, (e * self.d).sum(), (e * self.d ** 2).sum()]])
        if not self.has_g:
            B, C = B[:, :2], C[:2, :2]
        Sc = C - B.T @ lu.solve(B) + 1e-8 * np.eye(C.shape[0])
        logdetH = np.log(np.abs(lu.U.diagonal())).sum() + np.log(np.linalg.det(Sc))
        self.s, self.fe = s, fe
        self._lu, self._B, self._Sc = lu, B, Sc
        return f + 0.5 * logdetQ - 0.5 * logdetH

    # ------------------------------------------------------------------ posterior expectations by HMC
    def _grad(self, s, fe, Q, beta, tau):
        f, e, r = self._f(s, fe, Q, beta, tau)
        gs = -(Q @ s) + beta * self.At1 - beta * e + self.A.T @ r / tau ** 2
        gfe = [r.sum() / tau ** 2, self.n - e.sum()]
        if self.has_g:
            gfe.append(self.dpts.sum() - (e * self.d).sum())
        return f, gs, np.array(gfe)

    def posterior_targets(self, th, level, nsamp=500, burn=100, eps=0.2, nleap=10, seed=20261011):
        """HMC with mass matrix M = negative Hessian at the mode (bordered: s and the fixed effects).
        Momentum p ~ N(0, M) by perturbation: M = cK'K + sum_j e_j v_j v_j' + sum_i a_i a_i' / tau^2.
        Position step uses M^{-1} p via the sparse LU of the s-block and a Schur complement."""
        s2, phi, tau, beta = np.exp(th[0]), np.exp(th[1]), np.exp(th[2]), th[3]
        Q, _ = self.prior(s2, phi)
        KtK, var1, _ = self._qcache[phi]
        c = var1 / s2
        k2 = 1.0 / phi ** 2
        K = (k2 * sp.identity(self.N) + self.L).tocsc()
        s0, fe0 = self.s.copy(), self.fe[: 2 + self.has_g].copy()
        _, e0, _ = self._f(s0, np.r_[fe0, 0.0] if not self.has_g else fe0, Q, beta, tau)
        lu, B, Sc = self._lu, self._B, self._Sc
        nfe = fe0.size
        rng = np.random.default_rng(seed)
        e_in = np.where(self.inside, e0, 0.0)
        sq_e = np.sqrt(e_in)

        def Minv(ps, pf):
            Hip = lu.solve(ps)
            dfe = np.linalg.solve(Sc, pf - B.T @ Hip)
            return Hip - lu.solve(B @ dfe), dfe

        def draw_p():
            z1 = rng.normal(size=self.N)
            z2 = rng.normal(size=self.N) * sq_e
            z3 = rng.normal(size=self.n) / tau
            ps = np.sqrt(c) * (K.T @ z1) + beta * z2 + self.A.T @ z3
            pf = [z3.sum(), z2.sum()]
            if self.has_g:
                pf.append((z2 * self.d).sum())
            return ps, np.array(pf)

        def full_fe(fe):
            return fe if self.has_g else np.r_[fe, 0.0]

        s, fe = s0.copy(), fe0.copy()
        f, gs, gf = self._grad(s, full_fe(fe), Q, beta, tau)
        gf = gf[:nfe]
        wq = self.qw[self.inside]
        tot_m, tot_x, cnt, acc = 0.0, 0.0, 0, 0
        for it in range(nsamp + burn):
            ps, pf = draw_p()
            vs, vf = Minv(ps, pf)
            K0 = 0.5 * (ps @ vs + pf @ vf)
            sn, fen = s.copy(), fe.copy()
            ps_n, pf_n = ps + 0.5 * eps * gs, pf + 0.5 * eps * gf
            for l in range(nleap):
                vs, vf = Minv(ps_n, pf_n)
                sn, fen = sn + eps * vs, fen + eps * vf
                fn, gsn, gfn = self._grad(sn, full_fe(fen), Q, beta, tau)
                gfn = gfn[:nfe]
                if l < nleap - 1:
                    ps_n, pf_n = ps_n + eps * gsn, pf_n + eps * gfn
            ps_n, pf_n = ps_n + 0.5 * eps * gsn, pf_n + 0.5 * eps * gfn
            vs, vf = Minv(ps_n, pf_n)
            K1 = 0.5 * (ps_n @ vs + pf_n @ vf)
            if np.log(rng.uniform()) < (fn - K1) - (f - K0):
                s, fe, f, gs, gf = sn, fen, fn, gsn, gfn
                acc += 1
            if it >= burn:
                Fin = fe[0] + s[self.inside]
                tot_m += (wq * Fin).sum() / wq.sum()
                tot_x += (wq * (Fin > level)).sum() / wq.sum()
                cnt += 1
        return tot_m / cnt, tot_x / cnt, acc / (nsamp + burn)

    def corrected_targets(self, th, level, ndraw=120, seed=20261011):
        """Gaussian (Laplace) posterior with a third-order mean correction.
        Marginal variances from perturbation draws x = H^-1 g, g ~ N(0, H) (H = negative Hessian at the mode,
        bordered with the fixed effects). The Poisson term is the only non-quadratic one; its third
        derivative is -lam_j l_j (x) l_j (x) l_j along l_j = d eta_j / d w (eta_j = alpha + beta s_j + gamma d_j),
        so the third-order mean shift is delta = -1/2 H^-1 sum_j lam_j Var(eta_j) l_j.
        exceed_frac = sum_j w_j Phi((Fhat_j + delta_Fj - t) / sd_Fj), F_j = mu + s_j."""
        from scipy.special import ndtr
        s2, phi, tau, beta = np.exp(th[0]), np.exp(th[1]), np.exp(th[2]), th[3]
        Q, _ = self.prior(s2, phi)
        KtK, var1, _ = self._qcache[phi]
        c = var1 / s2
        K = (1.0 / phi ** 2 * sp.identity(self.N) + self.L).tocsc()
        fe = self.fe if self.has_g else np.r_[self.fe[:2], 0.0]
        _, e, _ = self._f(self.s, fe, Q, beta, tau)
        e_in = np.where(self.inside, e, 0.0)
        lu, B, Sc = self._lu, self._B, self._Sc
        rng = np.random.default_rng(seed)

        def Minv(ps, pf):
            Hip = lu.solve(ps)
            dfe = np.linalg.solve(Sc, pf - B.T @ Hip)
            return Hip - lu.solve(B @ dfe), dfe
        X = np.zeros((ndraw, self.N))
        XB = np.zeros((ndraw, 2 + self.has_g))
        sq_e = np.sqrt(e_in)
        for k in range(ndraw):
            z1, z2, z3 = rng.normal(size=self.N), rng.normal(size=self.N) * sq_e, rng.normal(size=self.n) / tau
            ps = np.sqrt(c) * (K.T @ z1) + beta * z2 + self.A.T @ z3
            pf = [z3.sum(), z2.sum()] + ([(z2 * self.d).sum()] if self.has_g else [])
            xs, xf = Minv(ps, np.array(pf))
            X[k], XB[k] = xs, xf
        # Var of F_j = mu + s_j, and of the log-intensity eta_j = alpha + beta s_j + gamma d_j
        var_F = ((X + XB[:, :1]) ** 2).mean(0)
        deta = beta * X + XB[:, 1:2] + (XB[:, 2:3] * self.d[None, :] if self.has_g else 0.0)
        var_eta = (deta ** 2).mean(0)
        # third-order mean shift: delta = -1/2 H^-1 sum_j lam_j Var(eta_j) l_j, l_j = d eta_j / d w
        lv = e_in * var_eta
        gs = beta * lv
        gf = [0.0, lv.sum()] + ([(lv * self.d).sum()] if self.has_g else [])
        ds, dfe = Minv(-0.5 * gs, -0.5 * np.array(gf))
        F = self.fe[0] + dfe[0] + self.s + ds
        wq = self.qw[self.inside]
        Fin, sd = F[self.inside], np.sqrt(np.maximum(var_F[self.inside], 1e-12))
        mean = float((wq * Fin).sum() / wq.sum())
        frac = float((wq * ndtr((Fin - level) / sd)).sum() / wq.sum())
        return mean, frac

    def targets(self, level):
        """posterior-mode plug-in (for comparison)."""
        F = self.fe[0] + self.s
        wq = self.qw[self.inside]
        Fin = F[self.inside]
        return float((wq * Fin).sum() / wq.sum()), float((wq * (Fin > level)).sum() / wq.sum())


def spde_estimate(x, y, v, roads, level, h=0.125):
    J = SPDEModel(x, y, v, roads, h=h)
    th0 = np.array([np.log(v.var() + 1e-3), np.log(0.6), np.log(0.3 * v.std() + 1e-3), 0.5])

    def obj(th):
        try:
            val = J.mode(th)
            return -val if np.isfinite(val) else 1e12
        except Exception:  # noqa: BLE001
            return 1e12
    r = minimize(obj, th0, method="L-BFGS-B",
                 bounds=[(-5, 3), (np.log(0.1), np.log(5.0)), (-6, 1), (-5, 5)],
                 options={"maxiter": 200, "eps": 1e-4, "ftol": 1e-7})
    J.mode(r.x)
    m_mode, x_mode = J.targets(level)
    m, xf = J.corrected_targets(r.x, level)
    return {"site_mean": m, "exceed_frac": xf, "mode_mean": m_mode, "mode_exceed": x_mode,
            "th": [float(z) for z in r.x]}

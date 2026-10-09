#!/usr/bin/env python
"""Joint model (linear mixed model + Weibull PH with current-value association)
with delayed entry, fitted by maximum likelihood.

Likelihood per patient (conditional on being in the study, T > entry):
    L_i = int p(y_i|u) p(T_i, d_i|u) p(u) du / int S(entry_i|u) p(u) du
Numerator: adaptive Gauss-Hermite (centred at per-patient posterior).
Denominator: Gauss-Hermite on the random-effects prior.
Cumulative hazard: Gauss-Legendre in w = s^k.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from numba import njit, prange


@njit(parallel=True, fastmath=True, cache=False)
def _gl_int(s, ab, glw):
    N, Q = ab.shape
    G = s.shape[1]
    out = np.empty((N, Q))
    for n in prange(N):
        for q in range(Q):
            c = ab[n, q]
            acc = 0.0
            for g in range(G):
                acc += glw[g] * np.exp(c * s[n, g])
            out[n, q] = acc
    return out

NQ_NUM = 11
NQ_DEN = 11
NGL = 12


def gh2(n):
    z, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / np.sqrt(2 * np.pi)
    Z1, Z2 = np.meshgrid(z, z, indexing="ij")
    W = np.outer(w, w).ravel()
    Zs = np.stack([Z1.ravel(), Z2.ravel()], 1)  # (Q,2)
    return Zs, W


CEN = {"logT0": 0.0, "mbar": 0.0}  # reparametrisation constants (conditioning only)


def unpack(th):
    b0, b1, b2, lsig, l11, l21, l22, llam, lk, gam, alp = th
    L = np.array([[np.exp(l11), 0.0], [l21, np.exp(l22)]])
    k = np.exp(lk)
    lam = np.exp(llam - k * CEN["logT0"] - alp * CEN["mbar"])
    return b0, b1, b2, np.exp(lsig), L, lam, k, gam, alp


class Model:
    def __init__(self, pat, mea):
        pat = pat.sort_values("id").reset_index(drop=True)
        idx = {v: i for i, v in enumerate(pat["id"].values)}
        self.N = N = len(pat)
        self.Z = pat["treatment"].values.astype(float)
        self.E = pat["entry"].values.astype(float)
        self.T = pat["time"].values.astype(float)
        self.D = pat["event"].values.astype(float)
        ii = mea["id"].map(idx).values
        t = mea["time"].values.astype(float)
        y = mea["value"].values.astype(float)
        self.n = np.bincount(ii, minlength=N).astype(float)
        self.Sy = np.bincount(ii, y, N)
        self.St = np.bincount(ii, t, N)
        self.Syy = np.bincount(ii, y * y, N)
        self.Sty = np.bincount(ii, t * y, N)
        self.Stt = np.bincount(ii, t * t, N)
        self.Zn, self.Wn = gh2(NQ_NUM)
        self.Zd, self.Wd = gh2(NQ_DEN)
        x, w = np.polynomial.legendre.leggauss(NGL)
        self.glx = (x + 1) / 2
        self.glw = w / 2
        # centring for numerator (N,2) and Cholesky (N,2,2)
        self.mu = np.zeros((N, 2))
        self.C = np.tile(np.eye(2), (N, 1, 1))

    def cumhaz(self, t, a, b, lam, k, gam, alp, Z):
        # t: (N,), a,b: (N,Q). H = lam e^{gam Z + alp a} int_0^{t^k} exp(alp b w^{1/k}) dw
        tk = t ** k
        s = (tk[:, None] * self.glx[None, :]) ** (1.0 / k)  # (N,G)
        I = tk[:, None] * _gl_int(s, np.ascontiguousarray(alp * b), self.glw)
        return lam * np.exp(gam * Z[:, None] + alp * a) * I

    def loglik_i(self, th, return_post=False):
        b0, b1, b2, sig, L, lam, k, gam, alp = unpack(th)
        Dm = L @ L.T
        Dinv = np.linalg.inv(Dm)
        logdetD = np.log(np.linalg.det(Dm))
        Z = self.Z
        # numerator nodes in the space of subject coefficients c = (a, b): c = mu + C z
        c = self.mu[:, None, :] + np.einsum("nij,qj->nqi", self.C, self.Zn)  # (N,Q,2)
        logdetC = np.log(np.abs(self.C[:, 0, 0] * self.C[:, 1, 1]))
        a = c[:, :, 0]
        b = c[:, :, 1]
        u = np.stack([a - (b0 + b2 * Z[:, None]), b - b1], axis=2)
        ss = (self.Syy[:, None] - 2 * a * self.Sy[:, None] - 2 * b * self.Sty[:, None]
              + self.n[:, None] * a * a + 2 * a * b * self.St[:, None]
              + b * b * self.Stt[:, None])
        ll_y = -0.5 * self.n[:, None] * np.log(2 * np.pi * sig ** 2) - 0.5 * ss / sig ** 2
        H = self.cumhaz(self.T, a, b, lam, k, gam, alp, Z)
        loghaz = (np.log(lam) + np.log(k) + (k - 1) * np.log(self.T)[:, None]
                  + gam * Z[:, None] + alp * (a + b * self.T[:, None]))
        ll_s = self.D[:, None] * loghaz - H
        quad = np.einsum("nqi,ij,nqj->nq", u, Dinv, u)
        ll_u = -np.log(2 * np.pi) - 0.5 * logdetD - 0.5 * quad
        zz = np.sum(self.Zn ** 2, 1)
        log_std = -np.log(2 * np.pi) - 0.5 * zz  # std normal density at z
        lw = ll_y + ll_s + ll_u - log_std[None, :] + logdetC[:, None] + np.log(self.Wn)[None, :]
        num = logsumexp(lw, axis=1)
        # denominator: u = L z on prior
        ud = self.Zd @ L.T  # (Q,2)
        ad = b0 + b2 * Z[:, None] + ud[None, :, 0]
        bd = b1 + ud[None, :, 1] + 0 * Z[:, None]
        Hd = self.cumhaz(self.E, ad, bd, lam, k, gam, alp, Z)
        den = logsumexp(-Hd + np.log(self.Wd)[None, :], axis=1)
        if return_post:
            p = np.exp(lw - num[:, None])
            m = np.einsum("nq,nqi->ni", p, c)
            d = c - m[:, None, :]
            V = np.einsum("nq,nqi,nqj->nij", p, d, d)
            return m, V
        return num - den

    def nll(self, th):
        v = -np.sum(self.loglik_i(th))
        return v if np.isfinite(v) else 1e12

    def recentre(self, th):
        m, V = self.loglik_i(th, return_post=True)
        V = V + 1e-8 * np.eye(2)
        self.mu = m
        self.C = np.linalg.cholesky(V)


def lmm_posterior(model, th):
    """Posterior of u under the LMM only (for initial centring)."""
    b0, b1, b2, sig, L, *_ = unpack(th)
    Dinv = np.linalg.inv(L @ L.T)
    N = model.N
    XtX = np.zeros((N, 2, 2))
    XtX[:, 0, 0] = model.n
    XtX[:, 0, 1] = XtX[:, 1, 0] = model.St
    XtX[:, 1, 1] = model.Stt
    r0 = model.Sy - model.n * (b0 + b2 * model.Z) - b1 * model.St
    r1 = model.Sty - model.St * (b0 + b2 * model.Z) - b1 * model.Stt
    P = XtX / sig ** 2 + Dinv[None]
    V = np.linalg.inv(P)
    m = np.einsum("nij,nj->ni", V, np.stack([r0, r1], 1) / sig ** 2)
    m = m + np.stack([b0 + b2 * model.Z, np.full(N, b1)], 1)
    return m, V


def lmm_nll(th4, model):
    b0, b1, b2, lsig, l11, l21, l22 = th4
    th = np.array([b0, b1, b2, lsig, l11, l21, l22, 0, 0, 0, 0.0])
    _, sig, = None, np.exp(lsig)
    L = np.array([[np.exp(l11), 0.0], [l21, np.exp(l22)]])
    Dm = L @ L.T
    # marginal per patient via sufficient stats: use Woodbury on 2x2
    N = model.N
    XtX = np.zeros((N, 2, 2))
    XtX[:, 0, 0] = model.n
    XtX[:, 0, 1] = XtX[:, 1, 0] = model.St
    XtX[:, 1, 1] = model.Stt
    mu0 = b0 + b2 * model.Z
    rr = (model.Syy - 2 * mu0 * model.Sy - 2 * b1 * model.Sty + model.n * mu0 ** 2
          + 2 * mu0 * b1 * model.St + b1 ** 2 * model.Stt)
    r0 = model.Sy - model.n * mu0 - b1 * model.St
    r1 = model.Sty - model.St * mu0 - b1 * model.Stt
    r = np.stack([r0, r1], 1)
    P = XtX / sig ** 2 + np.linalg.inv(Dm)[None]
    Pinv = np.linalg.inv(P)
    quad = rr / sig ** 2 - np.einsum("ni,nij,nj->n", r, Pinv, r) / sig ** 4
    logdet = model.n * np.log(sig ** 2) + np.log(np.linalg.det(Dm)) + np.log(np.linalg.det(P))
    return 0.5 * np.sum(quad + logdet + model.n * np.log(2 * np.pi))


def fit(data_dir):
    pat = pd.read_csv(f"{data_dir}/patients.csv")
    mea = pd.read_csv(f"{data_dir}/measurements.csv")
    model = Model(pat, mea)
    # 1) LMM initial
    y = mea["value"].values
    x0 = np.array([np.mean(y), 0.0, 0.0, np.log(np.std(y) / 2), np.log(np.std(y) / 2), 0.0, np.log(0.3)])
    r = minimize(lmm_nll, x0, args=(model,), method="L-BFGS-B")
    CEN["logT0"] = float(np.log(np.median(model.T)))
    CEN["mbar"] = float(np.mean(y))
    th = np.concatenate([r.x, [np.log(model.D.sum() / np.sum(model.T - model.E)) + CEN["logT0"], 0.0, 0.0, 0.0]])
    m, V = lmm_posterior(model, th)
    model.mu = m
    model.C = np.linalg.cholesky(V)
    # 2) joint fit: coarse grids first, then full adaptive grids with re-centring
    model.Zn, model.Wn = gh2(5)
    model.Zd, model.Wd = gh2(7)
    r = minimize(model.nll, th, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-12, "gtol": 1e-5})
    th = r.x; print(r.fun, r.nit, r.nfev, r.message, np.round(th, 4), flush=True)
    model.recentre(th)
    model.Zn, model.Wn = gh2(NQ_NUM)
    model.Zd, model.Wd = gh2(NQ_DEN)
    model.recentre(th)
    r = minimize(model.nll, th, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-12, "gtol": 1e-5})
    th = r.x; print(r.fun, r.nit, r.nfev, r.message, np.round(th, 4), flush=True)
    return th, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    t0 = time.time()
    th, r = fit(a.data_dir)
    b0, b1, b2, sig, L, lam, k, gam, alp = unpack(th)
    out = {"alpha": float(alp), "slope": float(b1), "treatment": float(gam)}
    for kk, v in out.items():
        if not np.isfinite(v):
            out[kk] = 0.0
    with open(a.output, "w") as f:
        json.dump(out, f)
    print(json.dumps(out), "b0=%.3f b2=%.3f sig=%.3f D=%s lam=%.3f k=%.3f nll=%.3f t=%.1fs" % (
        b0, b2, sig, np.round(L @ L.T, 3).tolist(), lam, k, r.fun, time.time() - t0))


if __name__ == "__main__":
    main()

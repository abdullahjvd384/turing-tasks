#!/usr/bin/env python
"""Joint model (linear mixed model + Weibull relative-risk model with current-value
association) fitted by full maximum likelihood, with exact handling of delayed entry
(left truncation): each patient's likelihood is conditioned on T_i > entry_i, with the
random effects integrated out of both numerator and denominator,

  L_i = [ int f(y_i|b) h(T_i|b)^d_i S(T_i|b) p(b) db ] / [ int S(entry_i|b) p(b) db ].

Numerator: f(y|b)p(b) = f(y) * N(b; mu_i, Sigma_i) exactly (Gaussian posterior given the
longitudinal data), so the remaining expectation of h^d S is taken under that Gaussian
with Gauss-Hermite quadrature (u1 marginal, then u0 | u1).  Denominator: the same
quadrature under the prior N(0, D).  Cumulative hazards int_0^t k s^(k-1) exp(c s) ds
use Gauss-Jacobi quadrature with weight x^(k-1) (exact treatment of the t^(k-1) factor).

Usage: python estimate.py --data-dir DIR --output FILE
"""
import argparse
import json
import math
import os
import sys
import time as _time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import roots_jacobi

import tempfile
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "jm_numba_cache"))
try:
    import numba as nb
    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False


# ----------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------
def load(data_dir):
    p = pd.read_csv(os.path.join(data_dir, "patients.csv"))
    m = pd.read_csv(os.path.join(data_dir, "measurements.csv"))
    p = p.sort_values("id").reset_index(drop=True)
    m = m[m["id"].isin(p["id"])]
    m = m[np.isfinite(m["value"]) & np.isfinite(m["time"])]
    m = m.sort_values(["id", "time"]).reset_index(drop=True)
    idx = {v: i for i, v in enumerate(p["id"].values)}
    pid = m["id"].map(idx).values.astype(np.int64)
    counts = np.bincount(pid, minlength=len(p))
    off = np.zeros(len(p) + 1, dtype=np.int64)
    off[1:] = np.cumsum(counts)
    Z = p["treatment"].values.astype(np.float64)
    E = np.maximum(p["entry"].values.astype(np.float64), 0.0)
    T = p["time"].values.astype(np.float64)
    T = np.maximum(T, E)
    T = np.maximum(T, 1e-8)
    D = p["event"].values.astype(np.float64)
    tm = m["time"].values.astype(np.float64)
    y = m["value"].values.astype(np.float64)
    return Z, E, T, D, tm, y, off


# ----------------------------------------------------------------------------------
# likelihood kernel
# ----------------------------------------------------------------------------------
def _patient_ll(i, theta, Z, E, T, Dl, tm, y, off, gx, lgw, gxa, lgwa, gxb, lgwb, jx, jw, use_trunc):
    b0 = theta[0]; b1 = theta[1]; b2 = theta[2]
    sig2 = math.exp(2.0 * theta[3])
    l11 = math.exp(theta[4]); l21 = theta[5]; l22 = math.exp(theta[6])
    d00 = l11 * l11; d01 = l11 * l21; d11 = l21 * l21 + l22 * l22
    loglam = theta[7]; k = math.exp(theta[8])
    gam = theta[9]; alp = theta[10]
    detD = d00 * d11 - d01 * d01
    i00 = d11 / detD; i01 = -d01 / detD; i11 = d00 / detD
    Q = gx.shape[0]
    G = jx.shape[0]
    z = Z[i]
    # ---------------- longitudinal part: exact marginal + Gaussian posterior ----------------
    s00 = 0.0; s01 = 0.0; s11 = 0.0; r0 = 0.0; r1 = 0.0; rr = 0.0
    ni = off[i + 1] - off[i]
    for j in range(off[i], off[i + 1]):
        t = tm[j]
        r = y[j] - (b0 + b1 * t + b2 * z)
        s00 += 1.0; s01 += t; s11 += t * t
        r0 += r; r1 += r * t; rr += r * r
    p00 = i00 + s00 / sig2; p01 = i01 + s01 / sig2; p11 = i11 + s11 / sig2
    detP = p00 * p11 - p01 * p01
    c00 = p11 / detP; c01 = -p01 / detP; c11 = p00 / detP
    q0 = r0 / sig2; q1 = r1 / sig2
    mu0 = c00 * q0 + c01 * q1
    mu1 = c01 * q0 + c11 * q1
    logfy = (-0.5 * ni * (math.log(2.0 * math.pi) + math.log(sig2)) - 0.5 * rr / sig2
             + 0.5 * (mu0 * q0 + mu1 * q1) - 0.5 * math.log(detD) - 0.5 * math.log(detP))
    # ---------------- survival part: E_post[h(T|b)^d S(T|b)] ----------------
    ti = T[i]
    base = loglam + gam * z + alp * (b0 + b2 * z)
    logtk = k * math.log(ti)
    sd1 = math.sqrt(c11)
    slope0 = c01 / c11
    sd0 = math.sqrt(max(c00 - c01 * c01 / c11, 1e-300))
    ev = Dl[i] > 0.5
    hconst = loglam + math.log(k) + (k - 1.0) * math.log(ti) + gam * z + alp * (b0 + b1 * ti + b2 * z)
    m = -1e300
    acc = 0.0
    for a in range(Q):
        u1 = mu1 + sd1 * gx[a]
        c = alp * (b1 + u1) * ti
        J = 0.0
        for g in range(G):
            J += jw[g] * math.exp(c * jx[g])
        logA = base + logtk + math.log(J)
        m0 = mu0 + slope0 * (u1 - mu1)
        for bq in range(Q):
            u0 = m0 + sd0 * gx[bq]
            v = -math.exp(logA + alp * u0) + lgw[a] + lgw[bq]
            if ev:
                v += hconst + alp * (u0 + u1 * ti)
            if v > m:
                acc = acc * math.exp(m - v) + 1.0
                m = v
            else:
                acc += math.exp(v - m)
    lnum = m + math.log(acc)
    # ---------------- truncation denominator: E_prior[S(entry|b)] ----------------
    ei = E[i]
    lden = 0.0
    if use_trunc and ei > 0.0:
        logek = k * math.log(ei)
        sdp1 = math.sqrt(d11)
        slp = d01 / d11
        sdp0 = math.sqrt(max(d00 - d01 * d01 / d11, 1e-300))
        accd = 0.0
        for a in range(gxa.shape[0]):
            u1 = sdp1 * gxa[a]
            c = alp * (b1 + u1) * ei
            J = 0.0
            for g in range(G):
                J += jw[g] * math.exp(c * jx[g])
            logA = base + logek + math.log(J)
            m0 = slp * u1
            for bq in range(gxb.shape[0]):
                u0 = m0 + sdp0 * gxb[bq]
                accd += math.exp(lgwa[a] + lgwb[bq] - math.exp(logA + alp * u0))
        lden = math.log(max(accd, 1e-300))
    return logfy + lnum - lden


def _ll_kernel(theta, Z, E, T, Dl, tm, y, off, gx, lgw, gxa, lgwa, gxb, lgwb, jx, jw, out, use_trunc):
    n = Z.shape[0]
    for i in prange(n):
        out[i] = _patient_ll(i, theta, Z, E, T, Dl, tm, y, off, gx, lgw, gxa, lgwa, gxb, lgwb, jx, jw, use_trunc)


if HAVE_NUMBA:
    prange = nb.prange
    try:
        _patient_ll = nb.njit(cache=True)(_patient_ll)
        _ll_kernel_nb = nb.njit(cache=True, parallel=True)(_ll_kernel)
    except Exception:  # cache directory not usable: compile without caching
        _patient_ll = nb.njit(_patient_ll.py_func if hasattr(_patient_ll, "py_func") else _patient_ll)
        _ll_kernel_nb = nb.njit(parallel=True)(_ll_kernel)
else:
    prange = range
    _ll_kernel_nb = _ll_kernel


def make_quad(Q, G):
    x, w = np.polynomial.hermite_e.hermegauss(Q)
    w = w / w.sum()
    return x, w


def jacobi_nodes(k, G):
    xi, w = roots_jacobi(G, 0.0, k - 1.0)
    x = 0.5 * (1.0 + xi)
    # int_0^1 k x^(k-1) g(x) dx = k 2^(-k) sum w g(x)
    return x, w * k * 2.0 ** (-k)


class _Timeout(Exception):
    pass


class _Res:
    def __init__(self, x, fun, nit, message):
        self.x = x; self.fun = fun; self.nit = nit; self.message = message


class Model:
    def __init__(self, data, Q=16, G=16, Qd1=20, Qd0=40):
        self.Z, self.E, self.T, self.D, self.tm, self.y, self.off = data
        # numerator (posterior-centred) nodes, and denominator (prior) nodes for u1 and u0|u1
        self.gx, self.gw = make_quad(Q, G)
        self.lgw = np.log(self.gw)
        self.gxa, gwa = make_quad(Qd1, G)
        self.lgwa = np.log(gwa)
        self.gxb, gwb = make_quad(Qd0, G)
        self.lgwb = np.log(gwb)
        self.G = G
        self.out = np.empty(len(self.Z))
        self.nevals = 0
        self.use_trunc = True
        self.deadline = None
        self.max_evals = None
        self.best = (np.inf, None)

    def loglik_vec(self, theta):
        theta = np.asarray(theta, dtype=np.float64)
        k = math.exp(theta[8])
        jx, jw = jacobi_nodes(k, self.G)
        _ll_kernel_nb(theta, self.Z, self.E, self.T, self.D, self.tm, self.y, self.off,
                      self.gx, self.lgw, self.gxa, self.lgwa, self.gxb, self.lgwb, jx, jw,
                      self.out, self.use_trunc)
        self.nevals += 1
        return self.out.copy()

    def nll(self, theta):
        if not np.all(np.isfinite(theta)) or abs(theta[8]) > 4 or abs(theta[3]) > 8 \
                or abs(theta[4]) > 8 or abs(theta[6]) > 8:
            return 1e100
        if ((self.deadline is not None and _time.time() > self.deadline)
                or (self.max_evals is not None and self.nevals >= self.max_evals)):
            raise _Timeout()
        v = self.loglik_vec(theta).sum()
        if not np.isfinite(v):
            return 1e100
        if -v < self.best[0]:
            self.best = (-v, np.array(theta, dtype=np.float64))
        return -v

    def grad(self, theta, h=1e-5):
        g = np.zeros_like(theta)
        for j in range(len(theta)):
            e = np.zeros_like(theta); e[j] = h * max(1.0, abs(theta[j]))
            g[j] = (self.nll(theta + e) - self.nll(theta - e)) / (2 * e[j])
        return g


# ----------------------------------------------------------------------------------
# starting values
# ----------------------------------------------------------------------------------
def start_values(data):
    Z, E, T, D, tm, y, off = data
    n = len(Z)
    pidx = np.repeat(np.arange(n), np.diff(off))
    X = np.column_stack([np.ones_like(tm), tm, Z[pidx]])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    # crude per-patient random effects
    sig = np.std(res) * 0.5
    th = np.zeros(11)
    th[0:3] = beta
    th[3] = math.log(max(sig, 1e-2))
    th[4] = math.log(max(np.std(res) * 0.8, 1e-2))
    th[5] = 0.0
    th[6] = math.log(0.3)
    # Weibull with delayed entry, no covariates: crude profile on k
    best = None
    for k in [0.6, 0.8, 1.0, 1.3, 1.7, 2.2, 3.0]:
        lam = D.sum() / np.sum(T ** k - E ** k)
        ll = np.sum(D * (np.log(lam * k) + (k - 1) * np.log(T))) - lam * np.sum(T ** k - E ** k)
        if best is None or ll > best[0]:
            best = (ll, lam, k)
    th[7] = math.log(best[1]); th[8] = math.log(best[2])
    th[9] = 0.0; th[10] = 0.0
    return th


def _run_stage(model, theta0, maxiter, gtol, hess_inv0=None):
    opts = {"maxiter": maxiter, "gtol": gtol}
    if hess_inv0 is not None:
        opts["hess_inv0"] = hess_inv0
    hinv = None
    try:
        res = minimize(model.nll, theta0, jac=model.grad, method="BFGS", options=opts)
        hinv = getattr(res, "hess_inv", None)
        if model.best[1] is not None and model.best[0] < res.fun:
            res = _Res(model.best[1], model.best[0], res.nit, "best seen")
    except _Timeout:
        if model.best[1] is None:
            res = _Res(np.asarray(theta0), np.inf, 0, "timeout before first eval")
        else:
            res = _Res(model.best[1], model.best[0], -1, "time budget reached; best point returned")
    return res, hinv


def fit(data, use_trunc=True, theta0=None, verbose=False, maxiter=500, time_budget=None,
        stage1=(16, 16, 24, 24), stage2=(30, 16, 40, 32)):
    """Two-stage BFGS: a cheap quadrature to get close, then an accurate one (posterior
    nodes Q=30, prior nodes 40 x 32) started from the stage-1 point and inverse Hessian."""
    t0 = _time.time()
    deadline = None if time_budget is None else t0 + time_budget
    if theta0 is None:
        theta0 = start_values(data)
    res, model = None, None
    hinv = None
    th = np.asarray(theta0, dtype=np.float64)
    for si, (Q, G, Qd1, Qd0) in enumerate([stage1, stage2]):
        if si == 1 and deadline is not None and _time.time() > deadline - 30:
            break
        m = Model(data, Q=Q, G=G, Qd1=Qd1, Qd0=Qd0)
        m.use_trunc = use_trunc
        m.deadline = deadline
        if si == 1:
            m.max_evals = 400  # refinement only; stops line searches stuck in FD noise
        h0 = None
        if hinv is not None and np.all(np.isfinite(hinv)):
            h0 = 0.5 * (hinv + hinv.T)
            try:
                np.linalg.cholesky(h0)
            except np.linalg.LinAlgError:
                h0 = None
        r, hinv = _run_stage(m, th, maxiter, 1e-4, h0)
        if verbose:
            print("stage %d: Q=%s nll=%.4f nit=%d nevals=%d time=%.1fs msg=%s" %
                  (si + 1, (Q, G, Qd1, Qd0), r.fun, r.nit, m.nevals, _time.time() - t0, r.message),
                  file=sys.stderr)
        if np.all(np.isfinite(r.x)) and np.isfinite(r.fun):
            th = np.asarray(r.x, dtype=np.float64)
            res, model = r, m
    if res is None:
        res = _Res(th, np.inf, 0, "no successful stage")
    return res, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    t_start = _time.time()
    out = None
    try:
        data = load(args.data_dir)
        # leave generous head-room under the 600 s limit (JIT compile + I/O included)
        res, model = fit(data, verbose=args.verbose, time_budget=480.0 - (_time.time() - t_start))
        th = res.x
        out = {"alpha": float(th[10]), "slope": float(th[1]), "treatment": float(th[9])}
        if not all(np.isfinite(v) for v in out.values()):
            out = None
    except Exception as exc:  # pragma: no cover - last-resort fallback
        print("estimation failed: %r" % (exc,), file=sys.stderr)
    if out is None:
        out = {"alpha": 0.0, "slope": 0.0, "treatment": 0.0}
        try:
            th = start_values(load(args.data_dir))
            out["slope"] = float(th[1])
        except Exception:
            pass
    if args.verbose:
        print("theta:", np.round(th, 4).tolist(), file=sys.stderr)
    with open(args.output, "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()

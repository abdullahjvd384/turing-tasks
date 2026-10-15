#!/usr/bin/env python3
"""Reference estimator for rainfall-tail-shape-hidden-scale.

Model fitted:  depth_t = s_t W_t with W_t iid generalized Pareto (unit scale, shape xi) and
log s_t = mu + sum of latent piecewise-constant factors, each a Markov chain on a small state
space.  The latent path is integrated out exactly by the forward-backward recursion on the
product state space, and the parameters are maximised by L-BFGS-B with the exact gradient
(Fisher identity: the gradient of the log-likelihood is the gradient of the expected
complete-data log-likelihood at the current parameters).

Structure is chosen from the data by BIC:
  * a fast factor whose values are held for at least MIN_RUN consecutive intervals (phase
    expanded chain): either one factor with a free 4-point law and one run-length rate, or a
    storm-type-coupled factor (a 2-state type regime, changing only when a new fast run starts,
    that carries its own level and selects the fast factor's run-length rate, law and 4-point
    grid);
  * 0-2 slow binary factors (two values, one redraw rate each) for seasons, years, etc.
The structure is searched on the first N_SEARCH intervals and the chosen model is then fitted to
the whole record, warm-started (the slow structure is decided on the prefix; see README).
Usage: python3 estimate.py --data-dir <DIR> --output <FILE>   (<DIR>/depths.csv -> {"xi": ...})
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from numba import njit
from scipy.optimize import minimize

MIN_RUN = 3
KF = int(os.environ.get("ESTIMATE_KF", "4"))        # points of the fast factor's value grid
N_SEARCH = int(os.environ.get("ESTIMATE_NSEARCH", "20000"))   # prefix used for the structure search
TIME_BUDGET = float(os.environ.get("ESTIMATE_BUDGET_SEC", "480"))
T0 = time.time()


# ============================================================================ numba core
@njit(cache=True, fastmath=True)
def _apply_axes(vec, out, Ks, strides, Tflat, toff, skip, backward):
    NS = vec.size
    Kmax = 0
    for c in range(Ks.size):
        if Ks[c] > Kmax:
            Kmax = Ks[c]
    tmp = np.empty(Kmax)
    for u in range(NS):
        out[u] = vec[u]
    for c in range(Ks.size):
        if c == skip:
            continue
        K = Ks[c]
        st = strides[c]
        blk = K * st
        o = toff[c]
        for b0 in range(0, NS, blk):
            for inner in range(st):
                base = b0 + inner
                for i in range(K):
                    tmp[i] = out[base + i * st]
                for v in range(K):
                    s = 0.0
                    if backward:
                        for w in range(K):
                            s += Tflat[o + v * K + w] * tmp[w]
                    else:
                        for w in range(K):
                            s += tmp[w] * Tflat[o + w * K + v]
                    out[base + v * st] = s


@njit(cache=True, error_model="numpy")
def _estep(x, xi, logs, Ks, strides, Tflat, toff, p0flat, poff, want_grad):
    n = x.size
    NS = logs.size
    C = Ks.size
    cc = 1.0 / xi + 1.0
    es = np.exp(-logs)
    a = np.empty(NS)
    pr = np.empty(NS)
    for u in range(NS):
        v = 1.0
        for c in range(C):
            v *= p0flat[poff[c] + (u // strides[c]) % Ks[c]]
        a[u] = v
    if want_grad:
        F = np.empty((n, NS))
        L = np.empty((n, NS))
        P = np.empty((n, NS))
    else:
        F = np.empty((1, 1))
        L = np.empty((1, 1))
        P = np.empty((1, 1))
    ll = 0.0
    lf = np.empty(NS)
    for t in range(n):
        if t > 0:
            _apply_axes(a, pr, Ks, strides, Tflat, toff, -1, False)
            for u in range(NS):
                a[u] = pr[u]
        mx = -1e300
        xt = x[t]
        for u in range(NS):
            Lu = np.log1p(xi * xt * es[u])
            v = -logs[u] - cc * Lu
            lf[u] = v
            if want_grad:
                L[t, u] = Lu
            if v > mx:
                mx = v
        s = 0.0
        for u in range(NS):
            p = np.exp(lf[u] - mx)
            if want_grad:
                P[t, u] = p
            a[u] *= p
            s += a[u]
        inv = 1.0 / s
        for u in range(NS):
            a[u] *= inv
        if want_grad:
            for u in range(NS):
                F[t, u] = a[u]
        ll += np.log(s) + mx
    N = np.zeros(Tflat.size)
    N0 = np.zeros(p0flat.size)
    Gs = np.zeros(NS)
    g = 0.0
    if not want_grad:
        return ll, g, Gs, N0, N
    beta = np.ones(NS)
    V = np.empty(NS)
    Ap = np.empty(NS)
    nb = np.empty(NS)
    for t in range(n - 1, -1, -1):
        s = 0.0
        for u in range(NS):
            s += F[t, u] * beta[u]
        inv = 1.0 / s
        xt = x[t]
        for u in range(NS):
            gm = F[t, u] * beta[u] * inv
            z = xt * es[u]
            w = z / (1.0 + xi * z)
            g += gm * (L[t, u] / (xi * xi) - cc * w)
            Gs[u] += gm * (-1.0 + cc * xi * w)
        if t == 0:
            for u in range(NS):
                gm = F[t, u] * beta[u] * inv
                for c in range(C):
                    N0[poff[c] + (u // strides[c]) % Ks[c]] += gm
            break
        for u in range(NS):
            V[u] = P[t, u] * beta[u]
            a[u] = F[t - 1, u]
        _apply_axes(a, pr, Ks, strides, Tflat, toff, -1, False)
        z = 0.0
        for u in range(NS):
            z += pr[u] * V[u]
        zi = 1.0 / z
        for c in range(C):
            K = Ks[c]
            st = strides[c]
            blk = K * st
            o = toff[c]
            _apply_axes(a, Ap, Ks, strides, Tflat, toff, c, False)
            for b0 in range(0, NS, blk):
                for inner in range(st):
                    base = b0 + inner
                    for i in range(K):
                        ai = Ap[base + i * st]
                        if ai == 0.0:
                            continue
                        for j in range(K):
                            N[o + i * K + j] += ai * Tflat[o + i * K + j] * V[base + j * st] * zi
        _apply_axes(V, nb, Ks, strides, Tflat, toff, -1, True)
        s2 = 0.0
        for u in range(NS):
            s2 += nb[u]
        sc = NS / s2
        for u in range(NS):
            beta[u] = nb[u] * sc
    return ll, g, Gs, N0, N


# ============================================================================ components
def _softmax0(eta):
    e = np.concatenate([[0.0], eta])
    p = np.exp(e - e.max())
    return p / p.sum()


def _sig(v):
    return 1.0 / (1.0 + np.exp(-v))


def _logit(p):
    return np.log(p / (1 - p))


def _phase_law(r, m):
    w = np.ones(m)
    w[m - 1] = 1.0 / r
    return w / w.sum()


class Binary:
    """slow factor: two values (0 and v), redraw rate r, law (1-q, q)"""
    K = 2
    size = 3
    nT = 2

    def init(self, dwell, amp=0.5):
        return np.array([_logit(1 / dwell), amp, 0.0])

    def bounds(self):
        return ([-13.0, -4.0, -6.0], [_logit(1 / 20.0), 4.0, 6.0])

    def split(self, th):
        return np.array([th[0], th[2]]), th[1:2]

    def join(self, tp, vp):
        return np.array([tp[0], vp[0], tp[1]])

    def values(self, vp):
        return np.array([0.0, vp[0]])

    def trans(self, tp):
        r = _sig(tp[0])
        pi = _softmax0(tp[1:])
        return (1 - r) * np.eye(2) + r * np.outer(np.ones(2), pi), pi

    def describe(self, th):
        tp, vp = self.split(th)
        pi = _softmax0(tp[1:])
        v = self.values(vp)
        m = (pi * v).sum()
        return ("slow", round(1 / _sig(tp[0]), 1), round(float(np.sqrt((pi * (v - m) ** 2).sum())), 3))


class Fast:
    """one fast factor: KF free values on a grid, free law, one redraw rate; runs >= MIN_RUN"""
    def __init__(self, KF=None, m=MIN_RUN):
        KF = KF or globals()["KF"]
        self.KF, self.m = KF, m
        self.K = KF * m
        self.nT = 1 + (KF - 1)
        self.size = self.nT + (KF - 1)

    def init(self, dwell, amp=0.45):
        return np.array([_logit(1 / dwell)] + [0.0] * (self.KF - 1) + list(amp * np.arange(1, self.KF)))

    def bounds(self):
        KF = self.KF
        return ([-13.0] + [-6.0] * (KF - 1) + [-4.0] * (KF - 1), [_logit(1 / 1.5)] + [6.0] * (KF - 1) + [4.0] * (KF - 1))

    def split(self, th):
        return th[:self.nT], th[self.nT:]

    def join(self, tp, vp):
        return np.concatenate([tp, vp])

    def values(self, vp):
        return np.repeat(np.concatenate([[0.0], vp]), self.m)

    def trans(self, tp):
        r = _sig(tp[0])
        pi = _softmax0(tp[1:])
        KF, m = self.KF, self.m
        T = np.zeros((KF * m, KF * m))
        for k in range(KF):
            for p in range(m - 1):
                T[k * m + p, k * m + p + 1] = 1.0
            T[k * m + m - 1, k * m + m - 1] = 1 - r
            for k2 in range(KF):
                T[k * m + m - 1, k2 * m] += r * pi[k2]
        p0 = (pi[:, None] * _phase_law(r, m)[None, :]).ravel()
        return T, p0

    def describe(self, th):
        tp, vp = self.split(th)
        r = _sig(tp[0])
        pi = _softmax0(tp[1:])
        v = np.concatenate([[0.0], vp])
        mu = (pi * v).sum()
        return ("fast", round(self.m - 1 + 1 / r, 1), round(float(np.sqrt((pi * (v - mu) ** 2).sum())), 3))


class CoupledFast:
    """storm-type regime synchronised with the fast factor.  States (type j, fast value k, phase p):
    phase p < m-1 -> p+1; at phase m-1 the fast value holds w.p. 1 - rF[j], otherwise a new run
    starts: the type stays (prob 1 - qT[j], new value from piF[j]) or is redrawn from piT (new type
    j2, value from piF[j2]).  Values vT[j] + vF[j][k] on type-specific KF-point grids.  Both factors
    hold every value for at least MIN_RUN intervals."""
    def __init__(self, KT=2, KF=None, m=MIN_RUN):
        KF = KF or globals()["KF"]
        self.KT, self.KF, self.m = KT, KF, m
        self.K = KT * KF * m
        self.nT = KT * (1 + KF) + (KT - 1)          # per type: logit rF, logit qT, etaF (KF-1); etaT
        self.nvT = KT - 1
        self.nvF = KT * (KF - 1)
        self.size = self.nT + self.nvT + self.nvF

    def init(self, fast_dwells, type_runs, type_levels, fast_vals, fast_eta=None):
        tp = []
        for j in range(self.KT):
            eta = [0.0] * (self.KF - 1) if fast_eta is None else list(fast_eta[j])
            tp += [_logit(1 / fast_dwells[j]), _logit(1 / type_runs[j])] + eta
        tp += [0.0] * (self.KT - 1)
        return np.concatenate([tp, list(type_levels), list(np.tile(fast_vals, self.KT))])

    def bounds(self):
        lo, hi = [], []
        for j in range(self.KT):
            lo += [-13.0, -13.0] + [-6.0] * (self.KF - 1)
            hi += [_logit(1 / 1.5), _logit(0.5)] + [6.0] * (self.KF - 1)
        lo += [-6.0] * (self.KT - 1)
        hi += [6.0] * (self.KT - 1)
        return (lo + [-4.0] * (self.nvT + self.nvF), hi + [4.0] * (self.nvT + self.nvF))

    def split(self, th):
        return th[:self.nT], th[self.nT:]

    def join(self, tp, vp):
        return np.concatenate([tp, vp])

    def values(self, vp):
        KT, KF = self.KT, self.KF
        vT = np.concatenate([[0.0], vp[:self.nvT]])
        vF = vp[self.nvT:].reshape(KT, KF - 1)
        v = np.empty(KT * KF)
        for j in range(KT):
            v[j * KF] = vT[j]
            v[j * KF + 1:(j + 1) * KF] = vT[j] + vF[j]
        return np.repeat(v, self.m)

    def _parts(self, tp):
        KT, KF = self.KT, self.KF
        rF = np.empty(KT)
        qT = np.empty(KT)
        piF = np.empty((KT, KF))
        pos = 0
        for j in range(KT):
            rF[j] = _sig(tp[pos])
            qT[j] = _sig(tp[pos + 1])
            piF[j] = _softmax0(tp[pos + 2:pos + 1 + KF])
            pos += 1 + KF
        piT = _softmax0(tp[pos:pos + KT - 1])
        return rF, qT, piF, piT

    def trans(self, tp):
        KT, KF, m = self.KT, self.KF, self.m
        rF, qT, piF, piT = self._parts(tp)
        T = np.zeros((self.K, self.K))
        for j in range(KT):
            for k in range(KF):
                b = (j * KF + k) * m
                for p in range(m - 1):
                    T[b + p, b + p + 1] = 1.0
                last = b + m - 1
                T[last, last] += 1 - rF[j]
                for k2 in range(KF):
                    T[last, (j * KF + k2) * m] += rF[j] * (1 - qT[j]) * piF[j, k2]
                for j2 in range(KT):
                    for k2 in range(KF):
                        T[last, (j2 * KF + k2) * m] += rF[j] * qT[j] * piT[j2] * piF[j2, k2]
        wT = np.array([piT[j] / qT[j] * (m - 1 + 1 / rF[j]) for j in range(KT)])
        wT /= wT.sum()
        p0 = np.zeros(self.K)
        for j in range(KT):
            ph = _phase_law(rF[j], m)
            p0[j * KF * m:(j + 1) * KF * m] = wT[j] * (piF[j][:, None] * ph[None, :]).ravel()
        return T, p0

    def describe(self, th):
        tp, vp = self.split(th)
        KT, KF, m = self.KT, self.KF, self.m
        rF, qT, piF, piT = self._parts(tp)
        vT = np.concatenate([[0.0], vp[:self.nvT]])
        vF = vp[self.nvT:].reshape(KT, KF - 1)
        wT = np.array([piT[j] / qT[j] * (m - 1 + 1 / rF[j]) for j in range(KT)])
        wT /= wT.sum()
        out = ["coupled", [round(float(w), 2) for w in wT]]
        for j in range(KT):
            vj = np.concatenate([[0.0], vF[j]])
            mu = (piF[j] * vj).sum()
            dwell = m - 1 + 1 / rF[j]
            out.append((round(float(vT[j] + mu), 2), round(dwell, 1), round(float(np.sqrt((piF[j] * (vj - mu) ** 2).sum())), 3),
                        round(dwell / qT[j], 0)))
        return tuple(out)


# ============================================================================ model
class Model:
    def __init__(self, x, comps):
        self.x = np.ascontiguousarray(x, dtype=np.float64)
        self.n = self.x.size
        self.comps = comps
        self.C = len(comps)
        self.Ks = np.array([c.K for c in comps], dtype=np.int64)
        st = np.ones(self.C, dtype=np.int64)
        for c in range(self.C - 2, -1, -1):
            st[c] = st[c + 1] * self.Ks[c + 1]
        self.strides = st
        self.NS = int(np.prod(self.Ks)) if self.C else 1
        self.toff = np.concatenate([[0], np.cumsum(self.Ks ** 2)]).astype(np.int64)
        self.poff = np.concatenate([[0], np.cumsum(self.Ks)]).astype(np.int64)
        self.idx = [(np.arange(self.NS) // st[c]) % self.Ks[c] for c in range(self.C)]
        self.offs = np.cumsum([2] + [c.size for c in comps])
        self.nev = 0

    def npar(self):
        return 2 + sum(c.size for c in self.comps)

    def unpack(self, th):
        return float(th[0]), float(th[1]), [th[self.offs[c]:self.offs[c + 1]] for c in range(self.C)]

    def build(self, th):
        xi, mu, parts = self.unpack(th)
        logs = np.full(self.NS, mu)
        Tl, p0l = [], []
        for c, comp in enumerate(self.comps):
            tp, vp = comp.split(parts[c])
            logs += comp.values(vp)[self.idx[c]]
            T, p0 = comp.trans(tp)
            Tl.append(T.ravel())
            p0l.append(p0)
        Tflat = np.concatenate(Tl) if self.C else np.zeros(0)
        p0flat = np.concatenate(p0l) if self.C else np.zeros(0)
        return xi, logs, parts, Tflat, p0flat

    def nll(self, th):
        self.nev += 1
        xi, logs, parts, Tflat, p0flat = self.build(th)
        ll, g, Gs, N0, N = _estep(self.x, xi, logs, self.Ks, self.strides, Tflat, self.toff, p0flat, self.poff, True)
        grad = np.zeros_like(th)
        if not np.isfinite(ll) or not np.isfinite(g):
            return 1e12, grad
        grad[0] = g
        grad[1] = Gs.sum()
        for c, comp in enumerate(self.comps):
            K = comp.K
            Nc = N[self.toff[c]:self.toff[c + 1]].reshape(K, K)
            N0c = N0[self.poff[c]:self.poff[c + 1]]
            tp, vp = comp.split(parts[c])
            gv = np.array([Gs[self.idx[c] == k].sum() for k in range(K)])
            gvp = np.empty(vp.size)
            h = 1e-6
            for i in range(vp.size):
                e = np.zeros(vp.size)
                e[i] = h
                gvp[i] = ((comp.values(vp + e) - comp.values(vp - e)) / (2 * h)) @ gv

            def Q(tpv):
                T, p0 = comp.trans(tpv)
                return (Nc * np.log(T + 1e-300)).sum() + (N0c * np.log(p0 + 1e-300)).sum()
            gtp = np.empty(tp.size)
            hh = 1e-5
            for i in range(tp.size):
                e = np.zeros(tp.size)
                e[i] = hh
                gtp[i] = (Q(tp + e) - Q(tp - e)) / (2 * hh)
            grad[self.offs[c]:self.offs[c + 1]] = comp.join(gtp, gvp)
        return -ll, -grad

    def fit(self, th0, maxiter=200):
        lo, hi = [1e-3, -10.0], [0.9, 10.0]
        for comp in self.comps:
            l, h = comp.bounds()
            lo += l
            hi += h
        th0 = np.clip(th0, lo, hi)
        r = minimize(self.nll, th0, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                     options={"maxiter": maxiter, "maxfun": int(1.5 * maxiter) + 10, "ftol": 1e-12,
                              "gtol": 1e-3, "maxcor": 25})
        return r.x, -r.fun

    def describe(self, th):
        _, _, parts = self.unpack(th)
        return [comp.describe(parts[c]) for c, comp in enumerate(self.comps)]


# ============================================================================ structure search
def log(msg, verbose):
    if verbose:
        print("[%6.1f s] %s" % (time.time() - T0, msg), file=sys.stderr, flush=True)


def bic(ll, k, n):
    return -2 * ll + k * np.log(n)


class _Stop(Exception):
    pass


def fit_stable(m, th0, maxiter, xi_tol=5e-5, patience=4):
    """L-BFGS-B with the exact gradient, stopped early once xi has been stable for `patience`
    iterations (the remaining parameters move along directions that do not change xi)."""
    lo, hi = [1e-3, -10.0], [0.9, 10.0]
    for comp in m.comps:
        l, h = comp.bounds()
        lo += l
        hi += h
    th0 = np.clip(th0, lo, hi)
    hist = []

    def cb(xk):
        hist.append(float(xk[0]))
        if len(hist) > patience and max(abs(hist[-1] - v) for v in hist[-patience - 1:-1]) < xi_tol:
            raise _Stop()
    last = {"x": th0, "f": None}

    def fun(th):
        f, g = m.nll(th)
        last["x"], last["f"] = th.copy(), f
        return f, g
    try:
        r = minimize(fun, th0, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)), callback=cb,
                     options={"maxiter": maxiter, "maxfun": int(1.5 * maxiter) + 10, "ftol": 1e-12,
                              "gtol": 1e-3, "maxcor": 25})
        return r.x, -r.fun
    except _Stop:
        return last["x"], -last["f"]


def _fit_candidate(args):
    """worker: (x, comps, th0, maxiter) -> (th, ll)"""
    x, comps, th0, maxiter = args
    m = Model(x, comps)
    return fit_stable(m, th0, maxiter)


def _fit_many(x, cands, maxiter, workers):
    """fit several (comps, th0) candidates, in parallel processes when workers > 1 (fork only)"""
    jobs = [(x, comps, th0, maxiter) for comps, th0 in cands]
    if workers > 1 and hasattr(os, "fork") and len(jobs) > 1:
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        with ctx.Pool(min(workers, len(jobs))) as pool:
            return pool.map(_fit_candidate, jobs)
    return [_fit_candidate(j) for j in jobs]


def estimate(x, verbose=False, workers=None):
    """Structure search on a prefix of the record (N_SEARCH intervals), then one fit of the chosen
    structure on the whole record, warm-started.  Stages: plain GPD -> one fast factor (two
    initial run lengths) -> slow binary factors by BIC (at most two) -> storm-type coupling of the
    fast factor (three initialisations: two level orderings and two run-length ratios), accepted
    kept when its likelihood on the prefix is at least the uncoupled model's (it nests it)."""
    n = x.size
    if workers is None:
        workers = max(1, min(2, os.cpu_count() or 1))
    xs = x[:min(n, N_SEARCH)]
    ns = xs.size
    # stage 0: plain GPD
    m0 = Model(xs, [])
    th, ll = fit_stable(m0, np.array([0.15, np.log(np.mean(xs))]), 100)
    log("gpd: xi %.4f ll %.2f" % (th[0], ll), verbose)
    # stage 1: one fast factor, started at two run lengths, best log-likelihood kept
    fast = Fast()
    m1 = Model(xs, [fast])
    cands = []
    for dwell in (4.0, 20.0):
        th0 = np.concatenate([th, fast.init(dwell)])
        th0[1] -= 0.45 * 1.5
        cands.append(([fast], th0))
    res = _fit_many(xs, cands, 120, workers)
    th, ll = res[int(np.argmax([r[1] for r in res]))]
    cur = dict(th=th, ll=ll, comps=[fast], bic=bic(ll, m1.npar(), ns))
    log("fast: xi %.4f ll %.2f %s" % (th[0], ll, m1.describe(th)), verbose)
    # stage 2: slow binary factors while BIC improves (at most two)
    for stage in range(2):
        comps = cur["comps"] + [Binary()]
        th0 = np.concatenate([cur["th"], comps[-1].init(500.0 if stage == 0 else 3000.0)])
        th0[1] -= 0.25
        m = Model(xs, comps)
        thc, llc = fit_stable(m, th0, 80)
        b = bic(llc, m.npar(), ns)
        log("slow +%d: xi %.4f ll %.2f bic %.1f (cur %.1f) %s" % (stage + 1, thc[0], llc, b, cur["bic"], m.describe(thc)), verbose)
        if b < cur["bic"]:
            cur = dict(th=thc, ll=llc, comps=comps, bic=b)
        else:
            break
    # stage 3: storm-type coupling of the fast factor.  Three initialisations (fast run lengths
    # (4, 20) with the wide type above or below the calm type, and (6, 40)), each fitted briefly
    # on the prefix; the best is refined and compared with the uncoupled model by BIC.
    fast_th = cur["th"][2:2 + fast.size]
    ftp, fvp = fast.split(fast_th)
    cands = []
    for lev, (fa, fb) in (((0.35, -0.35), (4.0, 20.0)), ((-0.35, 0.35), (4.0, 20.0)), ((0.5, -0.3), (6.0, 40.0))):
        cf = CoupledFast()
        th_c = cf.init((fa, fb), (25.0, 6.0), [lev[1] - lev[0]], fvp, fast_eta=[ftp[1:], ftp[1:]])
        th0 = np.concatenate([cur["th"][:2], th_c, cur["th"][2 + fast.size:]])
        th0[1] += lev[0]
        cands.append(([cf] + cur["comps"][1:], th0))
    res = _fit_many(xs, cands, 40, workers)
    k = int(np.argmax([r[1] for r in res]))
    comps, thc = cands[k][0], res[k][0]
    m = Model(xs, comps)
    thc, llc = fit_stable(m, thc, 100)
    b = bic(llc, m.npar(), ns)
    log("coupled (init %d): xi %.4f ll %.2f bic %.1f (cur %.1f) %s" % (k, thc[0], llc, b, cur["bic"], m.describe(thc)), verbose)
    # The coupled model nests the uncoupled one (equal levels, laws and run lengths for both
    # types), so it is kept whenever its likelihood is at least as high; a lower likelihood means
    # the coupled fit stopped in a poor local optimum and the uncoupled fit is kept.
    if llc >= cur["ll"]:
        cur = dict(th=thc, ll=llc, comps=comps, bic=b)
    # final: the chosen structure on the whole record, warm-started from the prefix fit
    if n > ns:
        m = Model(x, cur["comps"])
        left = TIME_BUDGET - (time.time() - T0)
        thf, llf = fit_stable(m, cur["th"], 100 if left > 0.5 * TIME_BUDGET else 40)
        log("full record: xi %.4f ll %.2f %s" % (thf[0], llf, m.describe(thf)), verbose)
        cur = dict(th=thf, ll=llf, comps=cur["comps"], bic=bic(llf, m.npar(), n))
    log("final: xi %.4f %s" % (cur["th"][0], Model(x, cur["comps"]).describe(cur["th"])), verbose)
    return float(cur["th"][0]), cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    x = np.loadtxt(os.path.join(args.data_dir, "depths.csv"), delimiter=",", skiprows=1, usecols=1)
    xi, _ = estimate(x, verbose=args.verbose, workers=args.workers)
    with open(args.output, "w") as fh:
        json.dump({"xi": xi}, fh)


if __name__ == "__main__":
    main()

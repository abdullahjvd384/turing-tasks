"""Sparse-transition version of the shipped engine (solution/estimate.py) plus the candidate
hidden-form component SeasonCoupledFast (season-modulated width of the type-coupled fast factor).

Every component still returns a dense K x K transition matrix from trans(tp); the Model converts it
once to a fixed sparsity pattern (CSR) and the numba kernels iterate over the non-zeros only.  For
the phase-expanded factors most rows have one non-zero (phase advance), so the cost per step drops
from NS * sum(K_c) to NS * sum(nnz_c / K_c).  Results are identical to the dense engine up to
floating-point rounding (checked by check_engine()).
"""
import os
import sys
import time

import numpy as np
import numba
from numba import njit, prange
from scipy.optimize import minimize

MIN_RUN = 3
KF = int(os.environ.get("ESTIMATE_KF", "4"))


# ============================================================================ numba core
@njit(cache=True, fastmath=True)
def _apply_axes(vec, out, Ks, strides, rp, rpoff, ci, vals, skip, backward):
    """out = vec propagated through every axis except `skip`: forward out = vec @ T_c (per axis),
    backward out = T_c @ vec.  Sparse rows: axis c, row i has non-zeros rp[rpoff[c]+i] .. rp[rpoff[c]+i+1]."""
    NS = vec.size
    Kmax = 0
    for c in range(Ks.size):
        if Ks[c] > Kmax:
            Kmax = Ks[c]
    tmp = np.empty(Kmax)
    res = np.empty(Kmax)
    for u in range(NS):
        out[u] = vec[u]
    for c in range(Ks.size):
        if c == skip:
            continue
        K = Ks[c]
        st = strides[c]
        blk = K * st
        r0 = rpoff[c]
        for b0 in range(0, NS, blk):
            for inner in range(st):
                base = b0 + inner
                for i in range(K):
                    tmp[i] = out[base + i * st]
                    res[i] = 0.0
                if backward:
                    for i in range(K):
                        s = 0.0
                        for idx in range(rp[r0 + i], rp[r0 + i + 1]):
                            s += vals[idx] * tmp[ci[idx]]
                        res[i] = s
                else:
                    for i in range(K):
                        ti = tmp[i]
                        if ti == 0.0:
                            continue
                        for idx in range(rp[r0 + i], rp[r0 + i + 1]):
                            res[ci[idx]] += ti * vals[idx]
                for i in range(K):
                    out[base + i * st] = res[i]


@njit(cache=True, error_model="numpy")
def _estep(x, xi, logs, Ks, strides, rp, rpoff, ci, vals, toff, p0flat, poff, want_grad):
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
            _apply_axes(a, pr, Ks, strides, rp, rpoff, ci, vals, -1, False)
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
    N = np.zeros(toff[C])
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
        _apply_axes(a, pr, Ks, strides, rp, rpoff, ci, vals, -1, False)
        z = 0.0
        for u in range(NS):
            z += pr[u] * V[u]
        zi = 1.0 / z
        for c in range(C):
            K = Ks[c]
            st = strides[c]
            blk = K * st
            o = toff[c]
            r0 = rpoff[c]
            _apply_axes(a, Ap, Ks, strides, rp, rpoff, ci, vals, c, False)
            for b0 in range(0, NS, blk):
                for inner in range(st):
                    base = b0 + inner
                    for i in range(K):
                        ai = Ap[base + i * st]
                        if ai == 0.0:
                            continue
                        for idx in range(rp[r0 + i], rp[r0 + i + 1]):
                            j = ci[idx]
                            N[o + i * K + j] += ai * vals[idx] * V[base + j * st] * zi
        _apply_axes(V, nb, Ks, strides, rp, rpoff, ci, vals, -1, True)
        s2 = 0.0
        for u in range(NS):
            s2 += nb[u]
        sc = NS / s2
        for u in range(NS):
            beta[u] = nb[u] * sc
    return ll, g, Gs, N0, N


@njit(cache=True, parallel=True)
def _estep_par(x, bounds, xi, logs, Ks, strides, rp, rpoff, ci, vals, toff, p0flat, poff, want_grad):
    """the E-step on consecutive chunks of the record in parallel (one thread per chunk); every chunk
    starts from the stationary law, so the chunked log-likelihood differs from the exact one only by
    the dependence across the chunk boundaries (one fast run per boundary)"""
    nc = bounds.size - 1
    NS = logs.size
    lls = np.zeros(nc)
    gs = np.zeros(nc)
    Gs = np.zeros((nc, NS))
    N0 = np.zeros((nc, p0flat.size))
    N = np.zeros((nc, toff[toff.size - 1]))
    for c in prange(nc):
        ll, g, Gsc, N0c, Nc = _estep(x[bounds[c]:bounds[c + 1]], xi, logs, Ks, strides, rp, rpoff, ci, vals, toff, p0flat, poff, want_grad)
        lls[c] = ll
        gs[c] = g
        Gs[c, :] = Gsc
        N0[c, :] = N0c
        N[c, :] = Nc
    return lls.sum(), gs.sum(), Gs.sum(axis=0), N0.sum(axis=0), N.sum(axis=0)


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
    """storm-type regime synchronised with the fast factor (as in the shipped reference v2)."""
    def __init__(self, KT=2, KF=None, m=MIN_RUN):
        KF = KF or globals()["KF"]
        self.KT, self.KF, self.m = KT, KF, m
        self.K = KT * KF * m
        self.nT = KT * (1 + KF) + (KT - 1)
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


class SeasonCoupledFast:
    """Candidate hidden form (b): a slow 'season' regime (KS levels) that shifts the level AND
    multiplies the width of the type-coupled fast factor.  States (season S, type j, fast value k,
    phase p).  At the end of a fast run (phase m-1) the value holds w.p. 1 - rF[j]; otherwise a new
    run starts: the season stays w.p. 1 - qS else is redrawn from piS, the type stays w.p. 1 - qT[j]
    else is redrawn from piT, and the new fast value is drawn from piF[j2].
    Value of state (S, j, k) = aS[S] + vT[j] + w[S] * g[j][k], with g[j] a KF-point grid of plain
    mean zero (g[j][0] = -sum of the others), w[0] = 1, aS[0] = 0, vT[0] = 0."""
    def __init__(self, KS=3, KT=2, KF=None, m=MIN_RUN):
        KF = KF or globals()["KF"]
        self.KS, self.KT, self.KF, self.m = KS, KT, KF, m
        self.K = KS * KT * KF * m
        # tp: per type [logit rF, logit qT, etaF (KF-1)]; etaT (KT-1); logit qS; etaS (KS-1)
        self.nT = KT * (1 + KF) + (KT - 1) + 1 + (KS - 1)
        self.nvT, self.nvS, self.nvW, self.nvF = KT - 1, KS - 1, KS - 1, KT * (KF - 1)
        self.size = self.nT + self.nvT + self.nvS + self.nvW + self.nvF

    def init(self, fast_dwells, type_runs, season_runs, type_levels, season_shifts, season_mults, grids,
             fast_eta=None, type_eta=None, season_eta=None):
        """grids: KT lists of KF values (plain mean zero: the first is dropped and recomputed)"""
        tp = []
        for j in range(self.KT):
            eta = [0.0] * (self.KF - 1) if fast_eta is None else list(fast_eta[j])
            tp += [_logit(1 / fast_dwells[j]), _logit(1 / type_runs[j])] + eta
        tp += ([0.0] * (self.KT - 1) if type_eta is None else list(type_eta))
        tp += [_logit(1 / season_runs)] + ([0.0] * (self.KS - 1) if season_eta is None else list(season_eta))
        vp = list(type_levels) + list(season_shifts) + list(np.log(season_mults))
        for j in range(self.KT):
            vp += list(np.asarray(grids[j], float)[1:])
        return np.concatenate([tp, vp])

    def bounds(self):
        lo, hi = [], []
        for j in range(self.KT):
            lo += [-13.0, -13.0] + [-6.0] * (self.KF - 1)
            hi += [_logit(1 / 1.5), _logit(0.5)] + [6.0] * (self.KF - 1)
        lo += [-6.0] * (self.KT - 1) + [-13.0] + [-6.0] * (self.KS - 1)
        hi += [6.0] * (self.KT - 1) + [_logit(0.5)] + [6.0] * (self.KS - 1)
        lo += [-4.0] * self.nvT + [-4.0] * self.nvS + [np.log(0.1)] * self.nvW + [-4.0] * self.nvF
        hi += [4.0] * self.nvT + [4.0] * self.nvS + [np.log(10.0)] * self.nvW + [4.0] * self.nvF
        return lo, hi

    def split(self, th):
        return th[:self.nT], th[self.nT:]

    def join(self, tp, vp):
        return np.concatenate([tp, vp])

    def _vparts(self, vp):
        KS, KT, KF = self.KS, self.KT, self.KF
        vT = np.concatenate([[0.0], vp[:self.nvT]])
        aS = np.concatenate([[0.0], vp[self.nvT:self.nvT + self.nvS]])
        w = np.concatenate([[1.0], np.exp(vp[self.nvT + self.nvS:self.nvT + self.nvS + self.nvW])])
        gf = vp[self.nvT + self.nvS + self.nvW:].reshape(KT, KF - 1)
        g = np.concatenate([-gf.sum(axis=1, keepdims=True), gf], axis=1)
        return vT, aS, w, g

    def values(self, vp):
        KS, KT, KF = self.KS, self.KT, self.KF
        vT, aS, w, g = self._vparts(vp)
        v = np.empty(KS * KT * KF)
        for S in range(KS):
            for j in range(KT):
                b = (S * KT + j) * KF
                v[b:b + KF] = aS[S] + vT[j] + w[S] * g[j]
        return np.repeat(v, self.m)

    def _parts(self, tp):
        KS, KT, KF = self.KS, self.KT, self.KF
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
        pos += KT - 1
        qS = _sig(tp[pos])
        piS = _softmax0(tp[pos + 1:pos + KS])
        return rF, qT, piF, piT, qS, piS

    def trans(self, tp):
        KS, KT, KF, m = self.KS, self.KT, self.KF, self.m
        rF, qT, piF, piT, qS, piS = self._parts(tp)
        T = np.zeros((self.K, self.K))
        for S in range(KS):
            pS = qS * piS
            pS[S] += 1 - qS
            for j in range(KT):
                pT = qT[j] * piT
                pT[j] += 1 - qT[j]
                # new-run target distribution over (S2, j2, k2), weighted by rF[j]
                tgt = rF[j] * (pS[:, None, None] * pT[None, :, None] * piF[None, :, :])      # KS x KT x KF
                for k in range(KF):
                    b = ((S * KT + j) * KF + k) * m
                    for p in range(m - 1):
                        T[b + p, b + p + 1] = 1.0
                    last = b + m - 1
                    T[last, last] += 1 - rF[j]
                    T[last, 0::m] += tgt.ravel()
        # stationary weights of (S, j) at an arbitrary time
        wT = np.array([piT[j] / qT[j] * (m - 1 + 1 / rF[j]) for j in range(KT)])
        wST = piS[:, None] * wT[None, :]
        wST /= wST.sum()
        p0 = np.zeros(self.K)
        for S in range(KS):
            for j in range(KT):
                ph = _phase_law(rF[j], m)
                b = (S * KT + j) * KF * m
                p0[b:b + KF * m] = wST[S, j] * (piF[j][:, None] * ph[None, :]).ravel()
        return T, p0

    def describe(self, th):
        tp, vp = self.split(th)
        rF, qT, piF, piT, qS, piS = self._parts(tp)
        vT, aS, w, g = self._vparts(vp)
        m = self.m
        out = ["season-coupled", "seasons", [round(float(p), 2) for p in piS], "shifts", [round(float(a), 2) for a in aS],
               "mults", [round(float(x), 2) for x in w], "season_runs", round(1 / qS, 1)]
        wT = np.array([piT[j] / qT[j] * (m - 1 + 1 / rF[j]) for j in range(self.KT)])
        wT /= wT.sum()
        out += ["types", [round(float(x), 2) for x in wT]]
        for j in range(self.KT):
            mu = (piF[j] * g[j]).sum()
            dwell = m - 1 + 1 / rF[j]
            out.append((round(float(vT[j] + mu), 2), round(dwell, 1), round(float(np.sqrt((piF[j] * (g[j] - mu) ** 2).sum())), 3),
                        round(dwell / qT[j], 0)))
        return tuple(out)


# ============================================================================ model
class Model:
    def __init__(self, x, comps, threads=1):
        self.x = np.ascontiguousarray(x, dtype=np.float64)
        self.n = self.x.size
        self.threads = max(1, int(threads))
        if self.threads > 1:
            numba.set_num_threads(min(self.threads, numba.config.NUMBA_NUM_THREADS))
            self.bounds = np.linspace(0, self.n, self.threads + 1).astype(np.int64)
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
        self.pattern = None          # fixed sparsity pattern, set at the first build()

    def npar(self):
        return 2 + sum(c.size for c in self.comps)

    def unpack(self, th):
        return float(th[0]), float(th[1]), [th[self.offs[c]:self.offs[c + 1]] for c in range(self.C)]

    def _set_pattern(self, Tl):
        """CSR pattern per axis from the structural non-zeros of the first transition matrices"""
        rp, ci, flat = [], [], []
        rpoff = []
        nz = 0
        for c, T in enumerate(Tl):
            K = T.shape[0]
            rpoff.append(len(rp))
            rows, cols = np.nonzero(T > 0)
            order = np.lexsort((cols, rows))
            rows, cols = rows[order], cols[order]
            counts = np.bincount(rows, minlength=K)
            rp += list(nz + np.concatenate([[0], np.cumsum(counts)]))
            ci += list(cols)
            flat.append(self.toff[c] + rows * K + cols)
            nz += rows.size
        self.pattern = dict(rp=np.array(rp, dtype=np.int64), rpoff=np.array(rpoff, dtype=np.int64),
                            ci=np.array(ci, dtype=np.int64), flat=np.concatenate(flat).astype(np.int64) if flat else np.zeros(0, np.int64))
        self.nnz = nz

    def build(self, th):
        xi, mu, parts = self.unpack(th)
        logs = np.full(self.NS, mu)
        Tl, p0l = [], []
        for c, comp in enumerate(self.comps):
            tp, vp = comp.split(parts[c])
            logs += comp.values(vp)[self.idx[c]]
            T, p0 = comp.trans(tp)
            Tl.append(T)
            p0l.append(p0)
        if self.pattern is None:
            self._set_pattern(Tl)
        Tflat = np.concatenate([T.ravel() for T in Tl]) if self.C else np.zeros(0)
        vals = Tflat[self.pattern["flat"]] if self.C else np.zeros(0)
        p0flat = np.concatenate(p0l) if self.C else np.zeros(0)
        return xi, logs, parts, vals, p0flat

    def _estep(self, xi, logs, vals, p0flat, want_grad=True):
        pt = self.pattern
        if self.threads > 1:
            return _estep_par(self.x, self.bounds, xi, logs, self.Ks, self.strides, pt["rp"], pt["rpoff"], pt["ci"], vals,
                              self.toff, p0flat, self.poff, want_grad)
        return _estep(self.x, xi, logs, self.Ks, self.strides, pt["rp"], pt["rpoff"], pt["ci"], vals,
                      self.toff, p0flat, self.poff, want_grad)

    def nll(self, th):
        self.nev += 1
        xi, logs, parts, vals, p0flat = self.build(th)
        ll, g, Gs, N0, N = self._estep(xi, logs, vals, p0flat, True)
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

    def loglik(self, th):
        xi, logs, parts, vals, p0flat = self.build(th)
        return self._estep(xi, logs, vals, p0flat, False)[0]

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


def bic(ll, k, n):
    return -2 * ll + k * np.log(n)


class _Stop(Exception):
    pass


def fit_stable(m, th0, maxiter, xi_tol=5e-5, patience=4):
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


# ============================================================================ checks
def check_engine(n=3000, seed=1):
    """Compare nll and gradient with the dense shipped engine on random parameters, and time both."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tasks", "task-382828", "solution"))
    import estimate as dense
    rng = np.random.default_rng(seed)
    x = np.exp(rng.normal(0, 0.5, n)) * (np.expm1(-0.1 * np.log(rng.random(n))) / 0.1)
    for label, comps_s, comps_d in (
            ("coupled2+2bin", [CoupledFast(2, 4), Binary(), Binary()], [dense.CoupledFast(2, 4), dense.Binary(), dense.Binary()]),
            ("coupled3+2bin", [CoupledFast(3, 4), Binary(), Binary()], [dense.CoupledFast(3, 4), dense.Binary(), dense.Binary()])):
        ms, md = Model(x, comps_s), dense.Model(x, comps_d)
        th = np.concatenate([[0.12, 0.3], rng.normal(0, 0.4, ms.npar() - 2)])
        for _ in range(2):
            t0 = time.time(); fs, gs = ms.nll(th); ts = time.time() - t0
            t0 = time.time(); fd, gd = md.nll(th); td = time.time() - t0
        print(f"{label}: NS {ms.NS} nnz {ms.nnz} dense {sum(k * k for k in ms.Ks)} | nll diff {abs(fs - fd):.3e} "
              f"grad max diff {np.max(np.abs(gs - gd)):.3e} | sparse {ts:.3f} s dense {td:.3f} s (n={n})")
    # season-coupled: finite-difference gradient check
    sc = SeasonCoupledFast(3, 2, 4)
    ms = Model(x, [sc, Binary()])
    th = np.concatenate([[0.12, 0.3], sc.init((5, 25), (25, 6), 40, [-0.8], [0.3, -0.3], [1.5, 0.6],
                                               [[-0.75, -0.25, 0.25, 0.75], [-0.2, -0.07, 0.07, 0.2]]), Binary().init(3000)])
    th[2:] += rng.normal(0, 0.05, th.size - 2)
    for _ in range(2):
        t0 = time.time(); f, g = ms.nll(th); ts = time.time() - t0
    gnum = np.empty_like(g)
    for i in range(th.size):
        e = np.zeros_like(th); e[i] = 1e-5
        gnum[i] = (ms.nll(th + e)[0] - ms.nll(th - e)[0]) / 2e-5
    print(f"season-coupled: NS {ms.NS} nnz {ms.nnz} | grad vs FD max rel diff "
          f"{np.max(np.abs(g - gnum) / (np.abs(gnum) + 1e-3)):.2e} max abs {np.max(np.abs(g - gnum)):.2e} | {ts:.3f} s per nll (n={n})")


def check_chunks(n=6000, seed=2):
    rng = np.random.default_rng(seed)
    x = np.exp(rng.normal(0, 0.5, n)) * (np.expm1(-0.1 * np.log(rng.random(n))) / 0.1)
    comps = lambda: [CoupledFast(2, 4), Binary(), Binary()]
    m1, m2 = Model(x, comps(), threads=1), Model(x, comps(), threads=2)
    th = np.concatenate([[0.12, 0.3], rng.normal(0, 0.4, m1.npar() - 2)])
    for _ in range(2):
        t0 = time.time(); f1, g1 = m1.nll(th); t1 = time.time() - t0
        t0 = time.time(); f2, g2 = m2.nll(th); t2 = time.time() - t0
    print(f"chunks: threads {numba.get_num_threads()} | nll serial {f1:.4f} chunked {f2:.4f} (diff {f2 - f1:+.4f}) "
          f"grad max diff {np.max(np.abs(g1 - g2)):.3e} | serial {t1:.3f} s chunked {t2:.3f} s (n={n})")


if __name__ == "__main__":
    check_engine(int(sys.argv[1]) if len(sys.argv) > 1 else 3000)
    check_chunks(int(sys.argv[2]) if len(sys.argv) > 2 else 6000)

"""Faster photon-by-photon likelihood + exact adjoint gradient (transposed state layout aT[n2, n1])."""
import numpy as np
import numba as nb
from scipy.linalg import expm, expm_frechet

TICK = 0.001
NTAB = 2048


@nb.njit(cache=True, fastmath=True)
def _mol(delays, colors, k0, k1, E1, E2, emT, init1, init2, grad, GE1, GE2, GemT, Gi1, Gi2, A, S):
    n1 = E1.shape[1]; n2 = E2.shape[1]
    a = np.empty((n2, n1)); tmp = np.empty((n2, n1)); pr = np.empty((n2, n1))
    for j in range(n2):
        for i in range(n1):
            a[j, i] = init1[i] * init2[j]
    ll = 0.0
    for k in range(k0, k1):
        d = delays[k]; c = colors[k]
        E1d = E1[d]; E2d = E2[d]
        tmp[:, :] = 0.0
        for q in range(n2):
            for p in range(n1):
                cf = a[q, p]
                for i in range(n1):
                    tmp[q, i] += cf * E1d[p, i]
        pr[:, :] = 0.0
        for q in range(n2):
            for j in range(n2):
                cf = E2d[q, j]
                for i in range(n1):
                    pr[j, i] += cf * tmp[q, i]
        s = 0.0
        for j in range(n2):
            for i in range(n1):
                u = pr[j, i] * emT[c, j, i]
                a[j, i] = u
                s += u
        S[k] = s
        ll += np.log(s)
        inv = 1.0 / s
        for j in range(n2):
            for i in range(n1):
                a[j, i] *= inv
                A[k, j, i] = a[j, i]
    if not grad:
        return ll
    beta = np.ones((n2, n1)); X = np.empty((n2, n1)); w = np.empty((n2, n1)); u = np.empty((n2, n1))
    ap = np.empty((n2, n1))
    for k in range(k1 - 1, k0 - 1, -1):
        d = delays[k]; c = colors[k]; s = S[k]
        E1d = E1[d]; E2d = E2[d]
        if k > k0:
            for j in range(n2):
                for i in range(n1):
                    ap[j, i] = A[k - 1, j, i]
        else:
            for j in range(n2):
                for i in range(n1):
                    ap[j, i] = init1[i] * init2[j]
        # tmp = ap E1 (rows q: sum_p ap[q,p] E1[p,i]);  w = E2^T ap  (w[j,p] = sum_r E2[r,j] ap[r,p])
        tmp[:, :] = 0.0
        for q in range(n2):
            for p in range(n1):
                cf = ap[q, p]
                for i in range(n1):
                    tmp[q, i] += cf * E1d[p, i]
        pr[:, :] = 0.0
        w[:, :] = 0.0
        for q in range(n2):
            for j in range(n2):
                cf = E2d[q, j]
                for i in range(n1):
                    pr[j, i] += cf * tmp[q, i]
                    w[j, i] += cf * ap[q, i]
        inv = 1.0 / s
        for j in range(n2):
            for i in range(n1):
                X[j, i] = emT[c, j, i] * beta[j, i] * inv
                GemT[c, j, i] += pr[j, i] * beta[j, i] * inv
        G1 = GE1[d]
        for j in range(n2):
            for p in range(n1):
                cf = w[j, p]
                for i in range(n1):
                    G1[p, i] += cf * X[j, i]
        G2 = GE2[d]
        for q in range(n2):
            for j in range(n2):
                acc = 0.0
                for i in range(n1):
                    acc += tmp[q, i] * X[j, i]
                G2[q, j] += acc
        # u[j,p] = sum_i X[j,i] E1[p,i];  beta[q,p] = sum_j E2[q,j] u[j,p]
        for j in range(n2):
            for p in range(n1):
                acc = 0.0
                for i in range(n1):
                    acc += X[j, i] * E1d[p, i]
                u[j, p] = acc
        beta[:, :] = 0.0
        for q in range(n2):
            for j in range(n2):
                cf = E2d[q, j]
                for p in range(n1):
                    beta[q, p] += cf * u[j, p]
    for j in range(n2):
        for i in range(n1):
            Gi1[i] += beta[j, i] * init2[j]
            Gi2[j] += beta[j, i] * init1[i]
    return ll


@nb.njit(cache=True, parallel=True)
def _all(delays, colors, starts, E1, E2, emT, init1, init2, grad, nchunk):
    nmol = starts.shape[0] - 1
    n1 = E1.shape[1]; n2 = E2.shape[1]
    nt = E1.shape[0] if grad else 1
    GE1 = np.zeros((nchunk, nt, n1, n1)); GE2 = np.zeros((nchunk, nt, n2, n2))
    GemT = np.zeros((nchunk, 3, n2, n1)); Gi1 = np.zeros((nchunk, n1)); Gi2 = np.zeros((nchunk, n2))
    lls = np.zeros(nchunk)
    A = np.empty((delays.shape[0], n2, n1)); S = np.empty(delays.shape[0])
    for ch in nb.prange(nchunk):
        for m in range(ch, nmol, nchunk):
            lls[ch] += _mol(delays, colors, starts[m], starts[m + 1], E1, E2, emT, init1, init2, grad,
                            GE1[ch], GE2[ch], GemT[ch], Gi1[ch], Gi2[ch], A, S)
    return lls.sum(), GE1.sum(0), GE2.sum(0), GemT.sum(0), Gi1.sum(0), Gi2.sum(0)


def table(Q):
    n = Q.shape[0]
    E = np.empty((NTAB, n, n))
    E[0] = np.eye(n)
    E1 = expm(Q * TICK)
    E[1] = E1
    for i in range(2, NTAB):
        E[i] = E[i - 1] @ E1
    return E, E1


def table_adjoint(E, E1, G):
    G = G.copy()
    g1 = np.zeros_like(E1)
    E1T = E1.T
    for i in range(NTAB - 1, 1, -1):
        g1 += E[i - 1].T @ G[i]
        G[i - 1] += G[i] @ E1T
    g1 += G[1]
    return g1


def stat(Q):
    n = Q.shape[0]
    A = np.vstack([Q.T, np.ones(n)])
    b = np.zeros(n + 1); b[-1] = 1
    return np.linalg.lstsq(A, b, rcond=None)[0]


def pack(mols):
    delays, colors, starts = [], [], [0]
    for ticks, col, _ in mols:
        d = np.diff(np.concatenate([[0], ticks]))
        dd, cc = [], []
        for di, ci in zip(d, col):
            while di >= NTAB:
                dd.append(NTAB - 1); cc.append(2); di -= NTAB - 1
            dd.append(di); cc.append(ci)
        delays.append(dd); colors.append(cc); starts.append(starts[-1] + len(dd))
    return (np.concatenate(delays).astype(np.int64), np.concatenate(colors).astype(np.int64),
            np.array(starts, np.int64))


def _emT(emis):
    em3 = np.concatenate([emis, np.ones((1,) + emis.shape[1:])])
    return np.ascontiguousarray(em3.transpose(0, 2, 1))


def value_and_grad(theta, data, build, nchunk=2, h=1e-7):
    Q1, Q2, emis = build(theta)
    E1t, E1 = table(Q1); E2t, E2 = table(Q2)
    i1, i2 = stat(Q1), stat(Q2)
    ll, GE1, GE2, GemT, Gi1, Gi2 = _all(*data, E1t, E2t, _emT(emis), i1, i2, True, nchunk)
    Gem = GemT.transpose(0, 2, 1)
    g1 = table_adjoint(E1t, E1, GE1); g2 = table_adjoint(E2t, E2, GE2)
    F1 = expm_frechet(Q1.T * TICK, g1, compute_expm=False) * TICK
    F2 = expm_frechet(Q2.T * TICK, g2, compute_expm=False) * TICK
    grad = np.zeros(len(theta))
    for j in range(len(theta)):
        t2 = theta.copy(); t2[j] += h
        q1, q2, em = build(t2)
        grad[j] = ((F1 * (q1 - Q1)).sum() + (F2 * (q2 - Q2)).sum() + (Gem[:2] * (em - emis)).sum()
                   + Gi1 @ (stat(q1) - i1) + Gi2 @ (stat(q2) - i2)) / h
    return ll, grad


def value(theta, data, build, nchunk=2):
    Q1, Q2, emis = build(theta)
    E1t, _ = table(Q1); E2t, _ = table(Q2)
    return _all(*data, E1t, E2t, _emT(emis), stat(Q1), stat(Q2), False, nchunk)[0]

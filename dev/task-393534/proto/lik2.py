"""Exact log-likelihood and adjoint gradient of the photon-by-photon product-chain model.

State: (s1, s2) with s1 in the conformation x Z chain (n1 states, one-tick matrix E1 = expm(Q1 tick)) and s2 in
the acceptor chain (n2 states, E2 = expm(Q2 tick)). Between photons the joint row vector a (an n1 x n2 matrix)
evolves as a <- E1[d]^T a E2[d] (E[d] = d-tick power), a photon of colour c multiplies a elementwise by emis[c].
Delays of NTAB ticks or more are split by 'null photons' (colour 2, emission 1).
"""
import numpy as np
import numba as nb
from scipy.linalg import expm, expm_frechet

TICK = 0.001
NTAB = 2048


@nb.njit(cache=True)
def _mol(delays, colors, k0, k1, E1, E2, emis, init1, init2, GE1, GE2, Gem, Gi1, Gi2, A):
    n1 = E1.shape[1]; n2 = E2.shape[1]
    a = np.empty((n1, n2)); tmp = np.empty((n1, n2)); pred = np.empty((n1, n2))
    for i in range(n1):
        for j in range(n2):
            a[i, j] = init1[i] * init2[j]
    ll = 0.0
    S = np.empty(k1 - k0)
    for k in range(k0, k1):
        d = delays[k]
        for i in range(n1):
            for j in range(n2):
                s = 0.0
                for q in range(n1):
                    s += E1[d, q, i] * a[q, j]
                tmp[i, j] = s
        s_tot = 0.0
        c = colors[k]
        for i in range(n1):
            for j in range(n2):
                s = 0.0
                for q in range(n2):
                    s += tmp[i, q] * E2[d, q, j]
                u = s * emis[c, i, j]
                a[i, j] = u
                s_tot += u
        S[k - k0] = s_tot
        ll += np.log(s_tot)
        for i in range(n1):
            for j in range(n2):
                a[i, j] /= s_tot
                A[k, i, j] = a[i, j]
    if GE1.shape[0] == 0:
        return ll
    # backward
    beta = np.ones((n1, n2)); X = np.empty((n1, n2)); aE2 = np.empty((n1, n2)); E1a = np.empty((n1, n2))
    nb_ = np.empty((n1, n2))
    for k in range(k1 - 1, k0 - 1, -1):
        d = delays[k]; c = colors[k]; s_tot = S[k - k0]
        # previous a
        if k > k0:
            for i in range(n1):
                for j in range(n2):
                    tmp[i, j] = A[k - 1, i, j]
        else:
            for i in range(n1):
                for j in range(n2):
                    tmp[i, j] = init1[i] * init2[j]
        # pred = E1^T a E2
        for i in range(n1):
            for j in range(n2):
                s = 0.0
                for q in range(n1):
                    s += E1[d, q, i] * tmp[q, j]
                E1a[i, j] = s
        for i in range(n1):
            for j in range(n2):
                s = 0.0
                for q in range(n2):
                    s += E1a[i, q] * E2[d, q, j]
                pred[i, j] = s
        for i in range(n1):
            for j in range(n2):
                X[i, j] = emis[c, i, j] * beta[i, j] / s_tot
                Gem[c, i, j] += pred[i, j] * beta[i, j] / s_tot
        # aE2 = a E2
        for i in range(n1):
            for j in range(n2):
                s = 0.0
                for q in range(n2):
                    s += tmp[i, q] * E2[d, q, j]
                aE2[i, j] = s
        # GE1[d][q, i] += sum_j aE2[q, j] X[i, j]
        for q in range(n1):
            for i in range(n1):
                s = 0.0
                for j in range(n2):
                    s += aE2[q, j] * X[i, j]
                GE1[d, q, i] += s
        # GE2[d][q, j] += sum_i E1a[i, q] X[i, j]
        for q in range(n2):
            for j in range(n2):
                s = 0.0
                for i in range(n1):
                    s += E1a[i, q] * X[i, j]
                GE2[d, q, j] += s
        # beta_{k-1} = E1 X E2^T
        for i in range(n1):
            for j in range(n2):
                s = 0.0
                for q in range(n2):
                    s += X[i, q] * E2[d, j, q]
                aE2[i, j] = s          # X E2^T
        for i in range(n1):
            for j in range(n2):
                s = 0.0
                for q in range(n1):
                    s += E1[d, i, q] * aE2[q, j]
                nb_[i, j] = s
        for i in range(n1):
            for j in range(n2):
                beta[i, j] = nb_[i, j]
    for i in range(n1):
        for j in range(n2):
            Gi1[i] += beta[i, j] * init2[j]
            Gi2[j] += beta[i, j] * init1[i]
    return ll


@nb.njit(cache=True, parallel=True)
def _all(delays, colors, starts, E1, E2, emis, init1, init2, grad, nchunk):
    nmol = starts.shape[0] - 1
    n1 = E1.shape[1]; n2 = E2.shape[1]
    nt = E1.shape[0] if grad else 0
    GE1 = np.zeros((nchunk, nt, n1, n1)); GE2 = np.zeros((nchunk, nt, n2, n2))
    Gem = np.zeros((nchunk, 3, n1, n2)); Gi1 = np.zeros((nchunk, n1)); Gi2 = np.zeros((nchunk, n2))
    lls = np.zeros(nchunk)
    A = np.empty((delays.shape[0], n1, n2))
    for ch in nb.prange(nchunk):
        for m in range(ch, nmol, nchunk):
            lls[ch] += _mol(delays, colors, starts[m], starts[m + 1], E1, E2, emis, init1, init2,
                            GE1[ch], GE2[ch], Gem[ch], Gi1[ch], Gi2[ch], A)
    return lls.sum(), GE1.sum(0), GE2.sum(0), Gem.sum(0), Gi1.sum(0), Gi2.sum(0)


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
    """Given dL/dE[d] for the table E[d] = E1^d, return dL/dE1."""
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
    p = np.linalg.lstsq(A, b, rcond=None)[0]
    return p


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


def value_and_grad(theta, data, build, nchunk=4, h=1e-7):
    """build(theta) -> (Q1, Q2, emis(2,n1,n2)). Exact gradient via adjoints; the cheap maps
    theta -> (Q1, Q2, emis, init) are differentiated by forward differences of step h."""
    Q1, Q2, emis = build(theta)
    E1t, E1 = table(Q1); E2t, E2 = table(Q2)
    em3 = np.concatenate([emis, np.ones((1,) + emis.shape[1:])])
    i1, i2 = stat(Q1), stat(Q2)
    ll, GE1, GE2, Gem, Gi1, Gi2 = _all(*data, E1t, E2t, em3, i1, i2, True, nchunk)
    g1 = table_adjoint(E1t, E1, GE1); g2 = table_adjoint(E2t, E2, GE2)
    # adjoint of the Frechet derivative: <G, L(A, dA)> = <L(A^T, G), dA>
    F1 = expm_frechet(Q1.T * TICK, g1, compute_expm=False) * TICK
    F2 = expm_frechet(Q2.T * TICK, g2, compute_expm=False) * TICK
    grad = np.zeros(len(theta))
    for j in range(len(theta)):
        t2 = theta.copy(); t2[j] += h
        q1, q2, em = build(t2)
        dQ1 = (q1 - Q1) / h; dQ2 = (q2 - Q2) / h; dem = (em - emis) / h
        di1 = (stat(q1) - i1) / h; di2 = (stat(q2) - i2) / h
        grad[j] = (F1 * dQ1).sum() + (F2 * dQ2).sum() + (Gem[:2] * dem).sum() + Gi1 @ di1 + Gi2 @ di2
    return ll, grad


def value(theta, data, build, nchunk=4):
    Q1, Q2, emis = build(theta)
    E1t, _ = table(Q1); E2t, _ = table(Q2)
    em3 = np.concatenate([emis, np.ones((1,) + emis.shape[1:])])
    return _all(*data, E1t, E2t, em3, stat(Q1), stat(Q2), False, nchunk)[0]


@nb.njit(cache=True, parallel=True)
def posterior(delays, colors, starts, E1, E2, emis, init1, init2):
    """Posterior state marginals (n1 x n2) at every photon (forward-backward)."""
    nmol = starts.shape[0] - 1
    n1 = E1.shape[1]; n2 = E2.shape[1]
    N = delays.shape[0]
    A = np.empty((N, n1, n2)); B = np.empty((N, n1, n2)); S = np.empty(N)
    for m in nb.prange(nmol):
        k0 = starts[m]; k1 = starts[m + 1]
        a = np.empty((n1, n2)); tmp = np.empty((n1, n2))
        for i in range(n1):
            for j in range(n2):
                a[i, j] = init1[i] * init2[j]
        for k in range(k0, k1):
            d = delays[k]; c = colors[k]
            for i in range(n1):
                for j in range(n2):
                    s = 0.0
                    for q in range(n1):
                        s += E1[d, q, i] * a[q, j]
                    tmp[i, j] = s
            st = 0.0
            for i in range(n1):
                for j in range(n2):
                    s = 0.0
                    for q in range(n2):
                        s += tmp[i, q] * E2[d, q, j]
                    a[i, j] = s * emis[c, i, j]; st += a[i, j]
            S[k] = st
            for i in range(n1):
                for j in range(n2):
                    a[i, j] /= st
                    A[k, i, j] = a[i, j]
        beta = np.ones((n1, n2)); X = np.empty((n1, n2))
        for k in range(k1 - 1, k0 - 1, -1):
            for i in range(n1):
                for j in range(n2):
                    B[k, i, j] = beta[i, j]
            d = delays[k]; c = colors[k]
            for i in range(n1):
                for j in range(n2):
                    X[i, j] = emis[c, i, j] * beta[i, j] / S[k]
            for i in range(n1):
                for j in range(n2):
                    s = 0.0
                    for q in range(n2):
                        s += X[i, q] * E2[d, j, q]
                    tmp[i, j] = s
            for i in range(n1):
                for j in range(n2):
                    s = 0.0
                    for q in range(n1):
                        s += E1[d, i, q] * tmp[q, j]
                    beta[i, j] = s
    return A * B

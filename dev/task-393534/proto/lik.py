"""Prototype photon-by-photon likelihood on the product chain (conformation x Z levels) (x) (acceptor phases)."""
import numpy as np
import numba as nb
from scipy.linalg import expm

TICK = 0.001
NTAB = 2048


@nb.njit(cache=True, parallel=True, fastmath=False)
def loglik(delays, colors, starts, E1, E2, emis, init1, init2):
    nmol = starts.shape[0] - 1
    n1 = E1.shape[1]; n2 = E2.shape[1]
    ntab = E1.shape[0]
    out = np.zeros(nmol)
    for m in nb.prange(nmol):
        a = np.empty((n1, n2)); tmp = np.empty((n1, n2)); b = np.empty((n1, n2))
        for i in range(n1):
            for j in range(n2):
                a[i, j] = init1[i] * init2[j]
        ll = 0.0
        for k in range(starts[m], starts[m + 1]):
            d = delays[k]
            while d > 0:
                step = d if d < ntab else ntab - 1
                # tmp = E1[step]^T a
                for i in range(n1):
                    for j in range(n2):
                        s = 0.0
                        for q in range(n1):
                            s += E1[step, q, i] * a[q, j]
                        tmp[i, j] = s
                # b = tmp E2[step]
                for i in range(n1):
                    for j in range(n2):
                        s = 0.0
                        for q in range(n2):
                            s += tmp[i, q] * E2[step, q, j]
                        b[i, j] = s
                for i in range(n1):
                    for j in range(n2):
                        a[i, j] = b[i, j]
                d -= step
            c = colors[k]
            s = 0.0
            for i in range(n1):
                for j in range(n2):
                    a[i, j] *= emis[c, i, j]
                    s += a[i, j]
            ll += np.log(s)
            for i in range(n1):
                for j in range(n2):
                    a[i, j] /= s
        out[m] = ll
    return out.sum()


def table(Q):
    n = Q.shape[0]
    E = np.empty((NTAB, n, n))
    E[0] = np.eye(n)
    E1 = expm(Q * TICK)
    E[1] = E1
    for i in range(2, NTAB):
        E[i] = E[i - 1] @ E1
    return E


def stat(Q):
    n = Q.shape[0]
    A = np.vstack([Q.T, np.ones(n)])
    b = np.zeros(n + 1); b[-1] = 1
    p = np.linalg.lstsq(A, b, rcond=None)[0]
    p = np.clip(p, 0, None)
    return p / p.sum()


def pack(mols):
    delays, colors, starts = [], [], [0]
    for ticks, col, _ in mols:
        d = np.diff(np.concatenate([[0], ticks]))
        delays.append(d); colors.append(col); starts.append(starts[-1] + len(d))
    return (np.concatenate(delays).astype(np.int64), np.concatenate(colors).astype(np.int64),
            np.array(starts, np.int64))

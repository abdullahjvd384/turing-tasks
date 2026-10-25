import numpy as np
from numba import njit, prange

@njit(cache=False)
def _one_trace(Kb, bidx, s0, n, pi0, Wloc, v0loc, alpha, c, beta, tmp):
    M = Kb.shape[1]
    for i in range(M):
        alpha[0, i] = pi0[i]
    ll = 0.0
    for k in range(1, n + 1):
        K = Kb[bidx[s0 + k - 1]]
        for j in range(M):
            tmp[j] = 0.0
        for i in range(M):
            ai = alpha[k - 1, i]
            for j in range(M):
                tmp[j] += ai * K[i, j]
        tot = 0.0
        for j in range(M):
            v = tmp[j]
            if v < 0.0:
                v = 0.0
            alpha[k, j] = v
            tot += v
        if tot <= 0.0:
            tot = 1e-300
        c[k] = tot
        inv = 1.0 / tot
        for j in range(M):
            alpha[k, j] *= inv
        ll += np.log(tot)
    for j in range(M):
        beta[j] = 1.0
    for k in range(n, 0, -1):
        b = bidx[s0 + k - 1]
        K = Kb[b]
        ick = 1.0 / c[k]
        Wb = Wloc[b]
        for i in range(M):
            ai = alpha[k - 1, i] * ick
            acc = 0.0
            for j in range(M):
                Wb[i, j] += ai * beta[j]
                acc += K[i, j] * beta[j]
            tmp[i] = acc * ick
        for i in range(M):
            beta[i] = tmp[i]
    for i in range(M):
        v0loc[i] += beta[i]
    return ll

@njit(parallel=True, cache=False)
def fwd_bwd_par(Kb, bidx, starts, lens, pi0, W, v0, nthreads):
    M = Kb.shape[1]
    nt = starts.shape[0]
    nmax = 0
    for t in range(nt):
        if lens[t] > nmax:
            nmax = lens[t]
    Wl = np.zeros((nthreads,) + W.shape)
    vl = np.zeros((nthreads, M))
    lls = np.zeros(nthreads)
    for th in prange(nthreads):
        alpha = np.empty((nmax + 1, M)); c = np.empty(nmax + 1)
        beta = np.empty(M); tmp = np.empty(M)
        for t in range(th, nt, nthreads):
            lls[th] += _one_trace(Kb, bidx, starts[t], lens[t], pi0, Wl[th], vl[th], alpha, c, beta, tmp)
    for th in range(nthreads):
        W += Wl[th]
        v0 += vl[th]
    return lls.sum()

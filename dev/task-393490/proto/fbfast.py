import math
import numpy as np
import numba as nb


@nb.njit(cache=False, fastmath=True)
def fb_one(y, x, sig, P, PT, pi, w, nsd):
    """Forward-backward of one trajectory with emission windows (cells within nsd*sig of y_k) and
    propagator band |i-j| <= w. Returns loglik, counts N (n x n), sum gamma (y-x)^2, gamma_0."""
    n = len(x); K = len(y)
    h = x[1] - x[0]
    half = int(math.ceil(nsd * sig / h))
    lo_k = np.empty(K, np.int64); hi_k = np.empty(K, np.int64)
    for k in range(K):
        c = int(round((y[k] - x[0]) / h))
        lo_k[k] = min(max(c - half, 0), n); hi_k[k] = max(min(c + half + 1, n), 0)
        if hi_k[k] <= lo_k[k]:
            # observation off grid: use nearest edge cells
            if c < 0:
                lo_k[k] = 0; hi_k[k] = min(half + 1, n)
            else:
                lo_k[k] = max(n - half - 1, 0); hi_k[k] = n
    W = 2 * half + 1
    A = np.zeros((K, W)); E = np.zeros((K, W)); cc = np.zeros(K)
    norm = 1.0 / (math.sqrt(2 * math.pi) * sig)
    inv = 1.0 / sig
    for k in range(K):
        for j in range(lo_k[k], hi_k[k]):
            d = (y[k] - x[j]) * inv
            E[k, j - lo_k[k]] = norm * math.exp(-0.5 * d * d)
    tot = 0.0
    for j in range(lo_k[0], hi_k[0]):
        v = pi[j] * E[0, j - lo_k[0]]; A[0, j - lo_k[0]] = v; tot += v
    cc[0] = tot
    for j in range(hi_k[0] - lo_k[0]):
        A[0, j] /= tot
    for k in range(1, K):
        l0 = lo_k[k - 1]; h0 = hi_k[k - 1]; l1 = lo_k[k]; h1 = hi_k[k]
        tot = 0.0
        for j in range(l1, h1):
            a = max(l0, j - w); b = min(h0, j + w + 1)
            acc = 0.0
            for i in range(a, b):
                acc += A[k - 1, i - l0] * PT[j, i]
            v = acc * E[k, j - l1]
            A[k, j - l1] = v; tot += v
        if tot <= 0.0:
            tot = 1e-300
        cc[k] = tot
        for j in range(h1 - l1):
            A[k, j] /= tot
    ll = 0.0
    for k in range(K):
        ll += math.log(cc[k])
    N = np.zeros((n, n))
    s2 = 0.0
    g0 = np.zeros(n)
    b = np.ones(W); bn = np.zeros(W); eb = np.zeros(W)
    for j in range(lo_k[K - 1], hi_k[K - 1]):
        d = y[K - 1] - x[j]; s2 += A[K - 1, j - lo_k[K - 1]] * d * d
    for k in range(K - 1, 0, -1):
        l0 = lo_k[k - 1]; h0 = hi_k[k - 1]; l1 = lo_k[k]; h1 = hi_k[k]
        ic = 1.0 / cc[k]
        for j in range(l1, h1):
            eb[j - l1] = E[k, j - l1] * b[j - l1] * ic
        for i in range(l0, h0):
            a = max(l1, i - w); bb = min(h1, i + w + 1)
            acc = 0.0
            ai = A[k - 1, i - l0]
            for j in range(a, bb):
                v = P[i, j] * eb[j - l1]
                acc += v
                N[i, j] += ai * v
            bn[i - l0] = acc
        for i in range(h0 - l0):
            b[i] = bn[i]
        for i in range(l0, h0):
            gm = A[k - 1, i - l0] * b[i - l0]
            d = y[k - 1] - x[i]
            s2 += gm * d * d
            if k == 1:
                g0[i] = gm
    return ll, N, s2, g0


@nb.njit(parallel=True, cache=False)
def fb_all(ys, starts, lens, x, sig, P_all, pi_all, w, tidx, nsd=7.0):
    T = len(starts); n = len(x)
    ll = np.zeros(T); Nc = np.zeros((T, n, n)); s2 = np.zeros(T); g0 = np.zeros((T, n))
    PTs = np.empty_like(P_all)
    for t in range(P_all.shape[0]):
        PTs[t] = P_all[t].T.copy()
    for t in nb.prange(T):
        l, N, s, g = fb_one(ys[starts[t]:starts[t] + lens[t]], x, sig, P_all[tidx[t]], PTs[tidx[t]], pi_all[tidx[t]], w, nsd)
        ll[t] = l; Nc[t] = N; s2[t] = s; g0[t] = g
    return ll, Nc, s2, g0

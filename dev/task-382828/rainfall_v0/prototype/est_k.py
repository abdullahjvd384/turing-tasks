"""Classical K-state HMM with GPD emissions (state-specific scale, common xi), free transition
matrix, Baum-Welch; K by BIC. This is the generic 'regime-switching' model an agent may write."""
import numpy as np
from numba import njit


@njit(cache=True)
def _em_pass(x, ls, A, pi0, xi):
    n = x.size
    K = ls.size
    c = 1.0 / xi + 1.0
    es = np.exp(-ls)
    B = np.empty((n, K))
    mxs = np.empty(n)
    for t in range(n):
        mx = -1e300
        for k in range(K):
            v = -ls[k] - c * np.log1p(xi * x[t] * es[k])
            B[t, k] = v
            if v > mx:
                mx = v
        mxs[t] = mx
        for k in range(K):
            B[t, k] = np.exp(B[t, k] - mx)
    F = np.empty((n, K))
    cs = np.empty(n)
    ll = 0.0
    for t in range(n):
        s = 0.0
        for k in range(K):
            if t == 0:
                v = pi0[k]
            else:
                v = 0.0
                for j in range(K):
                    v += F[t - 1, j] * A[j, k]
            v *= B[t, k]
            F[t, k] = v
            s += v
        for k in range(K):
            F[t, k] /= s
        cs[t] = s
        ll += np.log(s) + mxs[t]
    beta = np.ones(K)
    nb = np.empty(K)
    XiA = np.zeros((K, K))
    g = 0.0
    h = 0.0
    gl = np.zeros(K)   # d/d ls
    hl = np.zeros(K)
    g0 = np.zeros(K)
    occ = np.zeros(K)
    for t in range(n - 1, -1, -1):
        s = 0.0
        for k in range(K):
            s += F[t, k] * beta[k]
        for k in range(K):
            gm = F[t, k] * beta[k] / s
            occ[k] += gm
            if t == 0:
                g0[k] = gm
            z = x[t] * es[k]
            L = np.log1p(xi * z)
            w = z / (1.0 + xi * z)
            g += gm * (L / (xi * xi) - c * w)
            h += gm * (-2.0 * L / (xi ** 3) + 2.0 * w / (xi * xi) + c * w * w)
            # logf = -ls - c log(1 + xi x e^{-ls}); d/dls = -1 + c xi w ; d2 = -c xi w/(1+xi z)
            gl[k] += gm * (-1.0 + c * xi * w)
            hl[k] += gm * (-c * xi * w / (1.0 + xi * z))
        if t == 0:
            break
        for j in range(K):
            for k in range(K):
                XiA[j, k] += F[t - 1, j] * A[j, k] * B[t, k] * beta[k] / cs[t]
        for j in range(K):
            v = 0.0
            for k in range(K):
                v += A[j, k] * B[t, k] * beta[k]
            nb[j] = v / cs[t]
        for j in range(K):
            beta[j] = nb[j]
    return ll, XiA, g, h, gl, hl, g0, occ


def fit_k(x, K, xi0=0.15, n_iter=400, seed=0, tol=1e-4):
    rng = np.random.default_rng(seed)
    n = x.size
    lx = np.log(x)
    centre = np.log(np.median(x) / np.log(2.0))
    ls = centre + np.linspace(-0.8, 0.8, K) + rng.normal(0, 0.05, K) if K > 1 else np.array([centre])
    A = np.full((K, K), 0.2 / max(K - 1, 1)) + np.eye(K) * (0.8 - 0.2 / max(K - 1, 1)) if K > 1 else np.ones((1, 1))
    pi0 = np.full(K, 1.0 / K)
    xi = xi0
    ll_old = -np.inf
    for it in range(n_iter):
        ll, XiA, g, h, gl, hl, g0, occ = _em_pass(x, ls, A, pi0, xi)
        if abs(ll - ll_old) < tol and it > 20:
            break
        ll_old = ll
        if K > 1:
            A = XiA / XiA.sum(axis=1, keepdims=True)
            A = np.maximum(A, 1e-12)
            A /= A.sum(axis=1, keepdims=True)
        pi0 = np.maximum(g0, 1e-12)
        pi0 /= pi0.sum()
        step = -g / h if h < 0 else np.sign(g) * 0.01
        xi = float(min(max(xi + np.clip(step, -0.03, 0.03), 1e-3), 0.9))
        st = np.where(hl < 0, -gl / np.where(hl < 0, hl, -1.0), 0.0)
        ls = ls + np.clip(st, -0.3, 0.3)
    k = K * (K - 1) + K + 1
    return dict(xi=xi, ll=ll, ls=ls, A=A, K=K, k=k, bic=-2 * ll + k * np.log(n), iters=it + 1)


def fit_bic(x, Kmax=8, restarts=2):
    best = None
    out = []
    for K in range(1, Kmax + 1):
        cand = None
        for s in range(restarts if K > 1 else 1):
            r = fit_k(x, K, seed=s)
            if cand is None or r["ll"] > cand["ll"]:
                cand = r
        out.append((K, cand["xi"], cand["ll"], cand["bic"]))
        if best is None or cand["bic"] < best["bic"]:
            best = cand
        elif K >= best["K"] + 2:
            break
    best["trace"] = out
    return best

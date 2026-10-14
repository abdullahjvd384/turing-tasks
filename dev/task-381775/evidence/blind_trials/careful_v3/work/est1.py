"""Prototype: nonparametric G (grid) + piecewise-constant p(t) (fine bins), conditional-on-s MLE."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, logsumexp


def make_edges(t, width=0.1, qlo=0.003, qhi=0.997, outer=0.5):
    lo, hi = np.quantile(t, [qlo, qhi])
    lo = np.floor(lo / width) * width
    hi = np.ceil(hi / width) * width
    inner = np.arange(lo, hi + width / 2, width)
    # wider bins outside until data range, then open
    left = []
    x = lo - outer
    while x > t.min():
        left.append(x)
        x -= outer
    right = []
    x = hi + outer
    while x < t.max():
        right.append(x)
        x += outer
    edges = np.concatenate([np.array(left[::-1]), inner, np.array(right)])
    return edges  # interior edges; bins are (-inf,e0),[e0,e1),...,[e_last,inf)


def fit(y, s, width=0.1, K=200, M=300, edges=None, theta=None, pen=0.0, pen_kind="l2d1",
        maxiter=3000, verbose=False, x0=None, return_all=False):
    y = np.asarray(y, float); s = np.asarray(s, float)
    t = y / s; u = 1.0 / s
    n = len(y)
    if edges is None:
        edges = make_edges(t, width)
    J = len(edges) + 1
    bidx = np.searchsorted(edges, t, side="right")
    nj = np.bincount(bidx, minlength=J).astype(float)
    if theta is None:
        lo = y.min() - 0.1; hi = y.max() + 0.1
        theta = np.linspace(lo, hi, K)
    K = len(theta)
    # likelihood matrix
    Z = t[:, None] - theta[None, :] * u[:, None]
    L = np.exp(-0.5 * Z * Z)  # constant factor irrelevant
    # u grid
    ug = np.linspace(u.min(), u.max(), M)
    pos = (u - ug[0]) / (ug[1] - ug[0])
    i0 = np.clip(np.floor(pos).astype(int), 0, M - 2)
    fr = pos - i0
    # P[m,k,j]
    full_edges = np.concatenate([[-np.inf], edges, [np.inf]])
    mu = ug[:, None] * theta[None, :]  # M,K
    C = ndtr(full_edges[None, None, :] - mu[:, :, None])  # M,K,J+1
    P = np.diff(C, axis=2)  # M,K,J
    P2 = P.reshape(M * K, J)

    def unpack(x):
        a = x[:K]; b = x[K:]
        w = np.exp(a - logsumexp(a))
        return w, b

    def f(x):
        w, b = unpack(x)
        pi = np.exp(b)
        Lw = L @ w
        Q = (P2 @ pi).reshape(M, K)
        cm = Q @ w
        ci = cm[i0] * (1 - fr) + cm[i0 + 1] * fr
        ll = nj @ b + np.sum(np.log(Lw)) - np.sum(np.log(ci))
        D = np.bincount(i0, weights=(1 - fr) / ci, minlength=M) + np.bincount(i0 + 1, weights=fr / ci, minlength=M)
        gw = (L / Lw[:, None]).sum(0) - D @ Q
        ga = w * (gw - w @ gw)
        # d/dpi_j: sum_m D_m sum_k w_k P_mkj
        Wm = (D[:, None] * w[None, :]).reshape(M * K)
        gb = nj - pi * (Wm @ P2)
        obj = -ll / n; g = -np.concatenate([ga, gb]) / n
        # normalisation penalty
        mb = b.mean()
        obj += 0.5 * mb * mb
        g[K:] += mb / J
        if pen > 0:
            d = np.diff(b)
            if pen_kind == "l2d1":
                obj += pen * np.sum(d * d)
                gd = 2 * pen * d
            else:  # smooth TV
                eps = 1e-3
                r = np.sqrt(d * d + eps * eps)
                obj += pen * np.sum(r)
                gd = pen * d / r
            gg = np.zeros(J); gg[:-1] -= gd; gg[1:] += gd
            g[K:] += gg
        return obj, g

    if x0 is None:
        x0 = np.concatenate([np.zeros(K), np.zeros(J)])
    res = minimize(f, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, maxfun=maxiter * 2, ftol=1e-13, gtol=1e-9))
    w, b = unpack(res.x)
    mean = float(w @ theta)
    if verbose:
        print(res.message, res.nit, res.fun)
    if return_all:
        return dict(mean=mean, w=w, theta=theta, b=b, edges=edges, res=res, nll=res.fun * n)
    return mean

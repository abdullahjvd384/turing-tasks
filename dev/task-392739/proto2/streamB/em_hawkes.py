"""Exact EM for a K-type linear Hawkes with known gamma kernel and constant background (fully observed)."""
import numpy as np
from scipy.stats import gamma as G
def pairs(tt, cut):
    lo = np.searchsorted(tt, tt - cut); cnt = np.arange(len(tt)) - lo
    C = np.repeat(np.arange(len(tt)), cnt); P = np.concatenate([np.arange(a, c) for a, c in zip(lo, range(len(tt))) if c > a]) if cnt.sum() else np.zeros(0, int)
    return C, P
def em(tt, ty, K, T, gs, gm, iters=300, cut=45.0):
    sc = gm / gs; C, P = pairs(tt, cut)
    gv = G.pdf(tt[C] - tt[P], gs, scale=sc); comp = G.cdf(np.minimum(T - tt, cut), gs, scale=sc)
    n = len(tt); mu = np.full(K, n / (K * T)) * 0.5; Ah = np.full((K, K), 0.2)
    for _ in range(iters):
        lp = Ah[ty[C], ty[P]] * gv; tot = mu[ty].copy(); np.add.at(tot, C, lp)
        w = lp / tot[C]; wb = mu[ty] / tot
        mu = np.array([wb[ty == i].sum() / T for i in range(K)])
        num = np.zeros((K, K)); np.add.at(num, (ty[C], ty[P]), w)
        Ah = num / np.maximum(np.array([comp[ty == j].sum() for j in range(K)]), 1e-9)[None]
    return Ah, mu

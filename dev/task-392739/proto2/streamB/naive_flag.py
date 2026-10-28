"""Naive shortcuts on the flagged data. N1: K-type Hawkes EM on all detected cases, flags ignored (constant
background). N2: flagged detected imports fixed as background, every unflagged case forced to have a DETECTED parent
(parent weights normalised over earlier detected cases only; no background term for unflagged cases)."""
import numpy as np
from scipy.stats import gamma as G
from em_hawkes import em, pairs
def n2(tt, ty, imp, K, T, gs, gm, iters=400, cut=45.0):
    sc = gm / gs; C, P = pairs(tt, cut); keep = imp[C] == 0; C, P = C[keep], P[keep]
    gv = G.pdf(tt[C] - tt[P], gs, scale=sc); comp = G.cdf(np.minimum(T - tt, cut), gs, scale=sc)
    Ah = np.full((K, K), 0.2)
    for _ in range(iters):
        lp = Ah[ty[C], ty[P]] * gv; tot = np.zeros(len(tt)); np.add.at(tot, C, lp)
        w = lp / np.maximum(tot[C], 1e-300)
        num = np.zeros((K, K)); np.add.at(num, (ty[C], ty[P]), w)
        Ah = num / np.maximum(np.array([comp[ty == j].sum() for j in range(K)]), 1e-9)[None]
    return Ah

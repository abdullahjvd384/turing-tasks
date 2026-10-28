"""Upper bound on precision: exact EM (known gamma kernel, constant importation) on ALL infections, for the
planned data sizes. If even this is loose, partial observation cannot meet a fair tolerance."""
import sys, numpy as np
from scipy.stats import gamma as G
from sim import simulate
import sim
def em(tt, ty, K, T, gs, gm, iters=400):
    n = len(tt); mu = np.full(K, n / (K * T)); Ah = np.full((K, K), 0.2); sc = gm / gs
    lo = np.searchsorted(tt, tt - 50.0)
    C = np.concatenate([np.full(c - lo[c], c) for c in range(n)]); P = np.concatenate([np.arange(lo[c], c) for c in range(n)])
    gv = G.pdf(tt[C] - tt[P], gs, scale=sc); comp = G.cdf(T - tt, gs, scale=sc)
    for _ in range(iters):
        lp = Ah[ty[C], ty[P]] * gv; tot = mu[ty].copy(); np.add.at(tot, C, lp)
        w = lp / tot[C]; wb = mu[ty] / tot
        mu = np.array([wb[ty == i].sum() / T for i in range(K)])
        num = np.zeros((K, K)); np.add.at(num, (ty[C], ty[P]), w)
        Ah = num / np.array([comp[ty == j].sum() for j in range(K)])[None]
    return Ah
def simulate_all(seed, A, mu, T, gs, gm):
    # all infections: detection 1 for everyone
    return simulate(seed, A, mu, 1.0, 0.0, T, gs, gm, "const")
K = 3; A = np.array([[0.35, 0.15, 0.10], [0.20, 0.30, 0.15], [0.05, 0.15, 0.25]]); gs, gm = 3.0, 6.0
for T, scale in ((1095.0, 1.0), (1825.0, 2.0)):
    mu = np.array([0.8, 1.2, 0.6]) * scale; errs = []
    for seed in range(1, 6):
        tt, ty, ninf = simulate_all(seed, A, mu, T, gs, gm)
        errs.append(em(tt, ty, K, T, gs, gm) - A)
    e = np.array(errs)
    print(f"T={T:.0f} d, importation x{scale}: infections ~{ninf}; oracle RMSE per entry (max over entries) "
          f"{np.sqrt((e**2).mean(0)).max():.3f}; worst |error| {abs(e).max():.3f}", flush=True)

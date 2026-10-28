import time, numpy as np
from sim import simulate
from whittle import fit
A = np.array([[0.35, 0.20], [0.25, 0.30]]); mu = np.array([1.0, 1.5]); T, gs, gm = 1095.0, 3.0, 6.0
for label, pi0, pi1, form in (("full, const", 1.0, 0.0, "const"), ("partial, const", 0.25, 0.75, "const"),
                              ("partial, switch", 0.25, 0.75, "switch")):
    for seed in (1, 2):
        tim, typ, ninf = simulate(seed, A, mu, pi0, pi1, T, gs, gm, form)
        t0 = time.time(); Ah, muh, r = fit(tim, typ, 2, T, pi0, pi1, gs, gm, dt=0.5, starts=1)
        print(f"{label:16s} seed={seed} inf={ninf} det={len(tim)} dA={np.round(Ah-A,3).tolist()} "
              f"mu_hat={np.round(muh,2).tolist()} {time.time()-t0:.0f}s", flush=True)

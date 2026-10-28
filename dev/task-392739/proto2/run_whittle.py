import sys, time, numpy as np
from sim import simulate
from whittle import fit
A = np.array([[0.35, 0.15, 0.10], [0.20, 0.30, 0.15], [0.05, 0.15, 0.25]]); mu = np.array([0.8, 1.2, 0.6])
pi0, pi1, T, gs, gm = 0.25, 0.75, 1095.0, 3.0, 6.0
rho = max(abs(np.linalg.eigvals(A)))
for seed in range(1, 5):
    for form in ("switch", "ou"):
        tim, typ, ninf = simulate(seed, A, mu, pi0, pi1, T, gs, gm, form)
        t0 = time.time(); Ah, muh, r = fit(tim, typ, 3, T, pi0, pi1, gs, gm)
        err = Ah - A
        print(f"seed={seed} {form}: infections {ninf}, detected {len(tim)}; max|dA|={abs(err).max():.3f} "
              f"rho {max(abs(np.linalg.eigvals(Ah))):.3f} (true {rho:.3f}) {time.time()-t0:.0f}s conv={r.success}", flush=True)
        print("   dA =", np.round(err, 3).tolist(), flush=True)

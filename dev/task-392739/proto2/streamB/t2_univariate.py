import sys, time, numpy as np
sys.path.insert(0, ".."); from sim import simulate
from whittle_b import Whittle
D = np.array([[0.0, 0.0], [1.0, 1.0]]); T = 1460.0
for K, A, mu in ((1, np.array([[0.6]]), np.array([3.0])),
                 (2, np.array([[0.30, 0.25], [0.10, 0.35]]), np.array([1.5, 1.5]))):
    rho = max(abs(np.linalg.eigvals(A)))
    for seed in (1, 2, 3):
        tim, typ, n = simulate(seed, A, mu, 1.0, 0.0, T, 3.0, 6.0, "const")
        W = Whittle(tim, typ, K, T, 1.0, 0.0, 3.0, 6.0, fixed_D=D); t0 = time.time(); Ah, muh, _, _ = W.fit(starts=2)
        print(f"K={K} seed={seed} n={n} A_hat={np.round(Ah,3).tolist()} rho_hat={max(abs(np.linalg.eigvals(Ah))):.3f} true={rho:.3f} {time.time()-t0:.0f}s", flush=True)

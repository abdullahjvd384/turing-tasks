# Step 1: full observation, constant level, no level term, all frequencies: is Whittle unbiased?
import sys, time, numpy as np
sys.path.insert(0, ".."); from sim import simulate
from whittle_b import Whittle
rng = np.random.default_rng(11); M = rng.uniform(0.2, 1.0, (3, 3)); A = M * 0.6 / max(abs(np.linalg.eigvals(M)))
mu = np.array([1.0, 1.4, 0.8]); T = 1460.0; rho = max(abs(np.linalg.eigvals(A)))
for dt in (0.25,):
    for seed in (1, 2, 3):
        tim, typ, n = simulate(seed, A, mu, 1.0, 0.0, T, 3.0, 6.0, "const")
        D = np.array([[0.0, 0.0], [1.0, 1.0]])
        W = Whittle(tim, typ, 3, T, 1.0, 0.0, 3.0, 6.0, dt=dt, fixed_D=D); t0 = time.time(); Ah, muh, _, _ = W.fit(starts=2)
        print(f"dt={dt} seed={seed} n={n} rho_hat={max(abs(np.linalg.eigvals(Ah))):.3f} true={rho:.3f} maxdA={abs(Ah-A).max():.3f} mu={np.round(muh,2)} {time.time()-t0:.0f}s", flush=True)

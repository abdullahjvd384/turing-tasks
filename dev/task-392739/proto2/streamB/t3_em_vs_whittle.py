import sys, time, numpy as np
sys.path.insert(0, ".."); from sim import simulate
from em_hawkes import em
from whittle_b import Whittle
T = 1460.0; A = np.array([[0.6]]); mu = np.array([3.0]); D = np.array([[0.0, 0.0], [1.0, 1.0]])
for seed in range(1, 7):
    tim, typ, n = simulate(seed, A, mu, 1.0, 0.0, T, 3.0, 6.0, "const")
    t0 = time.time(); Ah, _ = em(tim, typ.astype(int), 1, T, 3.0, 6.0)
    W = Whittle(tim, typ, 1, T, 1.0, 0.0, 3.0, 6.0, fixed_D=D); Aw, _, _, _ = W.fit(starts=1)
    print(f"seed={seed} n={n} EM rho={Ah[0,0]:.3f} Whittle rho={Aw[0,0]:.3f} {time.time()-t0:.0f}s", flush=True)

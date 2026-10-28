import sys, time, numpy as np
sys.path.insert(0, ".."); from sim import simulate
from em_hawkes import em
T = 1460.0; A = np.array([[0.6]]); mu = np.array([3.0])
tim, typ, n = simulate(4, A, mu, 1.0, 0.0, T, 3.0, 6.0, "const")
for it in (300, 1000, 3000):
    t0 = time.time(); Ah, m = em(tim, typ.astype(int), 1, T, 3.0, 6.0, iters=it)
    print(f"iters={it} rho={Ah[0,0]:.4f} mu={m[0]:.3f} {time.time()-t0:.0f}s", flush=True)

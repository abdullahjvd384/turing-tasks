import numpy as np, sys, time
from etas_core import *
seed = int(sys.argv[1]); alpha = float(sys.argv[2]); delta = float(sys.argv[3]); ntar = float(sys.argv[4])
rng = np.random.default_rng(seed)
m0, b, mmax = 2.0, 1.0, 7.5
c, p, H, T = 0.005, 1.15, 60.0, 3650.0
beta = b * LN10; a = alpha * LN10
Eg = beta / (beta - a) * (1 - np.exp(-(beta - a) * (mmax - m0))) / (1 - np.exp(-beta * (mmax - m0)))
K = ntar / Eg
mu = float(sys.argv[5]) if len(sys.argv) > 5 else 2.0
t0 = time.time()
t, m = simulate(mu, K, alpha, b, c, p, H, T, m0, rng, mmax)
md = m0 + delta
recm = mask(t, m, 4.5, 0.75, 5.0)
rec = (m >= md) & recm
print(f"seed {seed} a {alpha} d {delta} n {ntar}: complete {t.size} (m>=md {np.sum(m>=md)}), recorded {rec.sum()}, masked among m>=md {1-rec.sum()/np.sum(m>=md):.1%}, max m {m.max():.2f} sim {time.time()-t0:.1f}s", flush=True)
t0 = time.time()
th, L, it = em_fit(t, m, m0, T, H)
bh = bvalue(m, m0)
print(f"  complete: n {nbranch(th[1], th[2], bh):.3f} K {th[1]:.4f} al {th[2]:.3f} c {th[3]:.4f} p {th[4]:.3f} mu {th[0]:.3f} b {bh:.3f} it {it} {time.time()-t0:.0f}s", flush=True)
tr, mr = t[rec], m[rec]
th, L, it = em_fit(tr, mr, md, T, H)
bh = bvalue(mr, md)
napp = nbranch(th[1], th[2], bh)
nex = th[1] * 10 ** ((bh - th[2]) * delta) * bh / (bh - th[2])
print(f"  naive recorded: n_app {napp:.3f} n_extrap {nex:.3f} K {th[1]:.4f} al {th[2]:.3f} c {th[3]:.4f} p {th[4]:.3f} mu {th[0]:.3f} b {bh:.3f}", flush=True)
s = m >= md
th, L, it = em_fit(t[s], m[s], md, T, H)
bh = bvalue(m[s], md)
print(f"  floor only (no masking): n_app {nbranch(th[1], th[2], bh):.3f} n_extrap {th[1]*10**((bh-th[2])*delta)*bh/(bh-th[2]):.3f} al {th[2]:.3f}", flush=True)

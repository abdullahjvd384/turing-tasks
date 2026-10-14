import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "C:/Users/abdul/selpub_trials/quick_v4/estimator")
from estimate import fit
rng = np.random.default_rng(int(sys.argv[1]))
for rep in range(3):
    N = 40000
    if rep == 0:
        th = rng.normal(0.2, 0.3, N)
    elif rep == 1:
        th = np.where(rng.random(N) < 0.6, 0.0, rng.normal(0.5, 0.2, N))
    else:
        th = rng.gamma(2, 0.1, N) - 0.05
    s = 0.1 + 0.4 * rng.beta(1, 2, N)
    y = rng.normal(th, s)
    t = y / s
    p = np.where(t > 1.96, 1.0, np.where(t > 0, 0.35, 0.12)) * (1 + 0 * t)
    k = rng.random(N) < p
    y, s = y[k][:11000], s[k][:11000]
    t0 = time.time()
    m, r, pp = fit(y, s)
    print(rep, len(y), "true", th.mean().round(4), "est", round(m, 4), "naive", y.mean().round(3), round(time.time() - t0, 1), "s", np.round(pp, 2))

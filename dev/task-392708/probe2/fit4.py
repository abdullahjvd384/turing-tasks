"""Reference candidate 3: timer searched on a wide grid, counts screened on the first third of the log."""
import numpy as np

import so2
from fit2 import tod_shape
from fit3 import run, saem


def best_tau(t, K, x, D, factors, P, seed):
    vals = [(run(t, K, dict(x, tau=x["tau"] * f), D, P, seed)[0], x["tau"] * f) for f in factors]
    return dict(x, tau=max(vals)[1]), max(vals)[0]


def start(t, T, K, v):
    rate = len(t) / T
    s0 = float(np.clip(v[0], .03, .4))
    d0 = float(np.clip(v[1], .7, .97))
    tau0 = float(np.clip(v[2], 80, 600))
    a0 = float(np.clip(v[3], 1.5, 12))
    mean_int = d0 * K / (rate * (1 - s0))
    return dict(s=s0, d=d0, tau=tau0, a=a0, scale=max(mean_int - tau0, 30.0) / a0, lsd=0.35, dwell=2500.0, T=T)


def screen_K(t3, T3, K, v, D):
    x = start(t3, T3, K, v)
    x, _ = best_tau(t3, K, x, D, (0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.4), 150, 7)
    x = saem(t3, T3, K, x, D, P=200, iters=6, burn=3, seed=20)
    x, val = best_tau(t3, K, x, D, (0.85, 0.95, 1.0, 1.05, 1.15), 200, 8)
    return x, val


def refine_K(t, T, K, x, D):
    x = dict(x, T=T)
    x = saem(t, T, K, x, D, P=200, iters=5, burn=2, seed=40)
    x, _ = best_tau(t, K, x, D, (0.9, 0.95, 1.0, 1.05, 1.1), 400, 9)
    x = saem(t, T, K, x, D, P=200, iters=5, burn=2, seed=60)
    x, _ = best_tau(t, K, x, D, (0.97, 1.0, 1.03), 400, 10)
    ll = float(np.mean([run(t, K, x, D, 1500, sd)[0] for sd in (11, 12)]))
    return x, ll


def estimate(t, T, Ks=range(2, 10), ntop=3):
    D = tod_shape(t)
    T3 = T / 3.0
    t3 = t[t < T3]
    init = so2.fit(t3, T3, Ks)
    scr = {K: screen_K(t3, T3, K, init[K][1], D) for K in Ks}
    top = sorted(scr, key=lambda k: -scr[k][1])[:ntop]
    res = {K: refine_K(t, T, K, scr[K][0], D) for K in top}
    b = max(res, key=lambda k: res[k][1])
    so2_full = so2.fit(t, T, Ks)
    so2_K = min(so2_full, key=lambda k: so2_full[k][0])
    return dict(K=b, x=res[b][0], ll={k: v[1] for k, v in res.items()}, scr={k: v[1] for k, v in scr.items()}, so2=so2_K, so2x=so2_full[so2_K][1])

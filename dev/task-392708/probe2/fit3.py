"""Reference candidate 2: stochastic-approximation EM with path sufficient statistics of the particle filter."""
import numpy as np
from scipy.special import digamma, polygamma

import mg
import pfs
import so2
from fit2 import tod_shape


def gamma_mle(mean, meanlog):
    s = np.log(mean) - meanlog
    a = max((3 - s + np.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s), 1.0) if s > 0 else 20.0
    for _ in range(20):
        a = max(a - (np.log(a) - digamma(a) - s) / (1 / a - polygamma(1, a)), 1.0)
    a = min(a, 40.0)
    return float(a), float(mean / a)


def run(t, K, x, D, P, seed):
    lS, hz, da = mg.tables(x["a"], x["scale"])
    nu = x["s"] * len(t) / x["T"]
    return pfs.pf_stats(t, K, x["tau"], lS, hz, da, x["dwell"], x["lsd"], x["d"], nu, P, seed, D)


def mstep(st, N, T):
    y = {}
    y["s"] = float(np.clip(st[2] / N, 0.002, 0.6))
    y["d"] = float(np.clip(st[0] / (st[0] + st[1]), 0.5, 0.995))
    y["a"], y["scale"] = gamma_mle(st[3] / st[5], st[4] / st[5])
    v = st[8] / st[6] - (st[7] / st[6]) ** 2
    y["lsd"] = float(np.clip(np.sqrt(max(v, 1e-4)), 0.03, 1.2))
    y["dwell"] = float(np.clip(T / st[6], 200.0, 40000.0))
    return y


def saem(t, T, K, x, D, P=200, iters=14, burn=6, seed=1):
    N = len(t)
    bar = None
    x = dict(x, T=T)
    for it in range(iters):
        _, st = run(t, K, x, D, P, seed + it)
        g = 1.0 if it < burn else 1.0 / (it - burn + 2)
        bar = st if bar is None else bar + g * (st - bar)
        x.update(mstep(bar, N, T))
    return x


def tau_scan(t, K, x, D, P=400, seed=50):
    best = (run(t, K, x, D, P, seed)[0], x["tau"])
    for f in (0.8, 0.9, 1.1, 1.2):
        y = dict(x, tau=x["tau"] * f)
        v = run(t, K, y, D, P, seed)[0]
        if v > best[0]:
            best = (v, y["tau"])
    return dict(x, tau=best[1])


def fit_K(t, T, K, v, D):
    rate = len(t) / T
    s0 = float(np.clip(v[0], .03, .4))
    d0 = float(np.clip(v[1], .7, .97))
    tau0 = float(np.clip(v[2], 60, 700))
    a0 = float(np.clip(v[3], 1.5, 12))
    mean_int = d0 * K / (rate * (1 - s0))
    x = dict(s=s0, d=d0, tau=tau0, a=a0, scale=max(mean_int - tau0, 30.0) / a0, lsd=0.35, dwell=2500.0)
    x = saem(t, T, K, x, D, iters=9, burn=5)
    x = tau_scan(t, K, x, D)
    x = saem(t, T, K, x, D, iters=9, burn=4, seed=100)
    x = tau_scan(t, K, x, D, seed=60)
    ll = float(np.mean([run(t, K, x, D, 1500, sd)[0] for sd in (11, 12)]))
    return x, ll


def estimate(t, T, Ks=range(2, 10)):
    D = tod_shape(t)
    init = so2.fit(t, T, Ks)
    res = {}
    for K in Ks:
        res[K] = fit_K(t, T, K, init[K][1], D)
    b = max(res, key=lambda k: res[k][1])
    return dict(K=b, x=res[b][0], ll={k: v[1] for k, v in res.items()}, so2=min(init, key=lambda k: init[k][0]))

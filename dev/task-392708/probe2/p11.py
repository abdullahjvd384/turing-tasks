"""The K=6 miss (#11): truth vs fit at K=6 and K=7; does an absolute timer grid plus a second start fix it?"""
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool

from p10 import spec


def refine(t, T, K, x, D, seed0):
    import fit3
    from fit4 import best_tau
    x = dict(x, T=T)
    x["tau"] = float(np.clip(x["tau"], 200, 400))
    for r in range(3):
        x = fit3.saem(t, T, K, x, D, P=200, iters=6, burn=2, seed=seed0 + 20 * r)
        vals = [(fit3.run(t, K, dict(x, tau=tau), D, 300, 9 + r)[0], tau) for tau in (220., 250., 280., 310., 340., 370., 400.)]
        x["tau"] = max(vals)[1]
    x = fit3.saem(t, T, K, x, D, P=200, iters=6, burn=2, seed=seed0 + 90)
    x, _ = best_tau(t, K, x, D, (0.94, 0.97, 1.0, 1.03, 1.06), 400, 15)
    x["tau"] = float(np.clip(x["tau"], 200, 400))
    ll = float(np.mean([fit3.run(t, K, x, D, 1500, sd)[0] for sd in (11, 12)]))
    return x, ll


def job(a):
    i, K, mode = a
    import fit3
    import mg
    s = spec(i)
    d = mg.simulate(s, 1500 + i)
    t = mg.observe(d, s, 1500 + i)
    T = d["T"]
    D = fit3.tod_shape(t)
    true = dict(s=s["nu"] * T / len(t), d=s["det"], tau=s["tau"], a=s["a"], scale=s["scale"], lsd=s["lsd"], dwell=s["dwell"], T=T)
    if mode == "truth":
        ll = float(np.mean([fit3.run(t, K, true, D, 1500, sd)[0] for sd in (11, 12)]))
        return i, K, mode, round(ll, 1), {k: round(v, 2) for k, v in true.items() if k != "T"}
    rate = len(t) / T
    s0, d0 = {"a": (0.12, 0.88), "b": (0.05, 0.80)}[mode]
    mean_int = d0 * K / (rate * (1 - s0))
    x0 = dict(s=s0, d=d0, tau=300.0, a=4.0, scale=max(mean_int - 300.0, 30.0) / 4.0, lsd=0.25, dwell=2500.0)
    x, ll = refine(t, T, K, x0, D, 100)
    return i, K, mode, round(ll, 1), {k: round(v, 2) for k, v in x.items() if k != "T"}


if __name__ == "__main__":
    jobs = [(11, 6, "truth"), (11, 6, "a"), (11, 6, "b"), (11, 7, "a"), (11, 7, "b"), (5, 4, "a"), (5, 4, "truth"), (2, 5, "a")]
    with Pool(4) as pool:
        for r in pool.imap(job, jobs):
            print(r)
            sys.stdout.flush()

"""Is a poor nuisance fit a search problem or a flat likelihood? Likelihood at the truth, at the fit, and EM from the truth."""
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool

from p8 import spec

FIT = {0: dict(s=.11, d=.97, tau=422., a=2.3, scale=289., lsd=.41, dwell=2369.),
       11: dict(s=.15, d=.97, tau=388., a=2.0, scale=328., lsd=.38, dwell=2597.),
       7: dict(s=.07, d=.95, tau=262., a=2.8, scale=177., lsd=.43, dwell=2350.)}


def job(i):
    import fit3
    import mg
    s = spec(i)
    d = mg.simulate(s, 1200 + i)
    t = mg.observe(d, s, 1200 + i)
    T = d["T"]
    D = fit3.tod_shape(t)
    K = s["K"]
    true = dict(s=s["nu"] * T / len(t), d=s["det"], tau=s["tau"], a=s["a"], scale=s["scale"], lsd=s["lsd"], dwell=s["dwell"], T=T)

    def L(x):
        return round(float(np.mean([fit3.run(t, K, dict(x, T=T), D, 1500, sd)[0] for sd in (11, 12)])), 1)
    em = fit3.saem(t, T, K, true, D, iters=12, burn=4, seed=300)
    taus = {f: L(dict(true, tau=s["tau"] * f)) for f in (0.7, 0.85, 1.0, 1.15, 1.3)}
    return i, K, L(true), L(FIT[i]), L(em), {k: round(v, 2) for k, v in em.items() if k != "T"}, taus, {k: round(v, 2) for k, v in true.items() if k != "T"}


if __name__ == "__main__":
    with Pool(3) as pool:
        for r in pool.imap(job, [0, 11, 7]):
            print(f"#{r[0]} K={r[1]} LL truth={r[2]} fit={r[3]} EM-from-truth={r[4]}\n   truth={r[7]}\n   em   ={r[5]}\n   tau profile={r[6]}")
            sys.stdout.flush()

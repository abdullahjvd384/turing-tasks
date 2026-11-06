import os, sys, time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool
from p3 import SPECS
def job(a):
    i, K, det, sh, P, seed = a
    import mg
    s = SPECS[i]; d = mg.simulate(s, 700 + i); t = mg.observe(d, s, 700 + i); T = d["T"]
    rate = len(t) / T; nu = sh * rate
    sc = max(det * K / (rate - nu) - s["tau"], 5.0) / s["a"]
    lS, hz, da = mg.tables(s["a"], sc)
    t0 = time.time()
    return a, mg.pf_meter(t, T, K, s["tau"], lS, hz, da, s["dwell"], s["lsd"], det, nu, P, seed), time.time() - t0
if __name__ == "__main__":
    jobs = []
    for P in (400, 1600, 6400):
        for seed in (1, 2):
            jobs += [(0, 4, .90, .13, P, seed), (0, 5, .95, .05, P, seed), (1, 6, .85, .15, P, seed), (1, 8, .95, .05, P, seed)]
    with Pool(4) as pool:
        for a, ll, dt in pool.imap(job, jobs):
            print(f"set {a[0]} K={a[1]} det={a[2]} share={a[3]} P={a[4]} seed={a[5]} LL={ll:.1f} t={dt:.0f}s"); sys.stdout.flush()

import os, sys, time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool
SPECS = [
 dict(days=30, K=4, tau=240., a=4., scale=120., dwell=1800., lsd=0.4, diurnal=0.25),
 dict(days=30, K=6, tau=300., a=3., scale=200., dwell=2400., lsd=0.4, diurnal=0.25),
 dict(days=30, K=8, tau=240., a=4., scale=120., dwell=1800., lsd=0.5, diurnal=0.25),
 dict(days=30, K=10, tau=180., a=3., scale=150., dwell=3000., lsd=0.4, diurnal=0.2),
]
def job(i):
    import mg
    s = SPECS[i]; d = mg.simulate(s, 500 + i); t = d["t"]; rate = len(t) / d["T"]
    t0 = time.time(); res = []
    for K in range(max(2, s["K"] - 2), s["K"] + 3):
        # mean interval implied by the pooled rate; keep a and tau true, set the scale (operational mean m ~ 1)
        mean_x = K / rate - s["tau"]
        sc = max(mean_x, 5.0) / s["a"]
        lS, hz, da = mg.tables(s["a"], sc)
        res.append((K, round(sc, 1), round(mg.pf_loglik(t, d["T"], K, s["tau"], lS, hz, da, s["dwell"], s["lsd"], 500, 1), 1)))
    return i, s, len(t), res, time.time() - t0
if __name__ == "__main__":
    with Pool(4) as pool:
        for i, s, n, res, dt in pool.imap_unordered(job, range(4)):
            print(f"true K={s['K']} tau={s['tau']} a={s['a']} scale={s['scale']} n={n} t={dt:.0f}s"); b = max(r[2] for r in res)
            for r in res: print(f"   K={r[0]} scale={r[1]} LL-best={r[2]-b:.1f}")
            sys.stdout.flush()

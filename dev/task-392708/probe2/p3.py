import os, sys, time, json
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool
B = dict(days=30, dwell=2400., lsd=0.4, diurnal=0.25)
SPECS = [
 dict(B, K=4, tau=240., a=4., scale=120., det=.88, nu=.0007),
 dict(B, K=6, tau=300., a=3., scale=200., det=.85, nu=.0010),
 dict(B, K=8, tau=240., a=4., scale=120., det=.90, nu=.0020),
 dict(B, K=10, tau=180., a=3., scale=150., det=.85, nu=.0030),
]
GRID = [(.95, .05), (.90, .10), (.85, .15), (.80, .20)]   # det, spurious share of the log
def job(a):
    i, K, det, sh = a
    import mg
    s = SPECS[i]; d = mg.simulate(s, 700 + i); t = mg.observe(d, s, 700 + i); T = d["T"]
    rate = len(t) / T; nu = sh * rate
    mean_int = det * K / (rate - nu)
    sc = max(mean_int - s["tau"], 5.0) / s["a"]
    lS, hz, da = mg.tables(s["a"], sc)
    return i, K, det, sh, sc, mg.pf_meter(t, T, K, s["tau"], lS, hz, da, s["dwell"], s["lsd"], det, nu, 400, 1), len(t), 1 - s["det"] * 0
if __name__ == "__main__":
    import mg, ctl
    for i, s in enumerate(SPECS):
        d = mg.simulate(s, 700 + i); t = mg.observe(d, s, 700 + i)
        true_sh = s["nu"] * d["T"] / len(t)
        print(f"#{i} K={s['K']} det={s['det']} true spurious share={true_sh:.3f} n={len(t)} scan(tau)={ctl.scan_max(t, s['tau'])} curve={ctl.scan_curve(t,[60,120,180,240,300,400,600])} dip1h={ctl.dip_K(t,d['T'],s['tau'],3600.)[0]:.1f} peak={ctl.peak_K(t,d['T'],s['tau'])[0]:.1f}")
    jobs = [(i, K, de, sh) for i, s in enumerate(SPECS) for K in range(s["K"] - 2, s["K"] + 3) for de, sh in GRID]
    res = {}
    t0 = time.time()
    with Pool(4) as pool:
        for r in pool.imap_unordered(job, jobs):
            res[r[:4]] = r[5]
    print("elapsed", round(time.time() - t0))
    for i, s in enumerate(SPECS):
        best = max(v for k, v in res.items() if k[0] == i)
        print(f"#{i} true K={s['K']}  LL - best, rows K, cols (det, share) {GRID}")
        for K in range(s["K"] - 2, s["K"] + 3):
            print(f"   K={K:2d} " + " ".join(f"{res[(i, K, de, sh)] - best:8.1f}" for de, sh in GRID))

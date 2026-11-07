import os, sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool
from p5 import spec
WRONG = {2: (6, dict(s=.10, d=.87, tau=375., a=2.4, c=1., lsd=.40, dwell=2400.)), 11: (5, dict(s=.14, d=.82, tau=280., a=2.2, c=1., lsd=.40, dwell=2400.))}
def job(a):
    i, kind = a
    import mg, fit2
    s = spec(i); s["scale"] = s["mx"] / s["a"]
    d = mg.simulate(s, 800 + i); t = mg.observe(d, s, 800 + i); T = d["T"]
    D = fit2.tod_shape(t)
    if kind == "true":
        K = s["K"]; x = dict(s=s["nu"] * T / len(t), d=s["det"], tau=s["tau"], a=s["a"], c=1., lsd=s["lsd"], dwell=s["dwell"])
    else:
        K, x = WRONG[i]; x = dict(x)
    names = ["s", "d", "tau", "a", "c", "lsd", "dwell"]
    start = np.mean([fit2.ll(t, T, K, x, D, 1600, sd) for sd in (11, 12)])
    for frac in (1.0, 0.5):
        x, _, _ = fit2.search(t, T, K, x, D, 300, names, frac)
    end = np.mean([fit2.ll(t, T, K, x, D, 1600, sd) for sd in (11, 12)])
    return i, kind, K, round(start, 1), round(end, 1), {k: round(v, 2) for k, v in x.items()}
if __name__ == "__main__":
    with Pool(4) as pool:
        for r in pool.imap(job, [(2, "true"), (2, "wrong"), (11, "true"), (11, "wrong")]):
            print(r); sys.stdout.flush()

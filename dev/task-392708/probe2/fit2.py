"""Reference candidate: particle-filter likelihood, coordinate search per machine count."""
import numpy as np
import mg, so2

def tod_shape(t, nb=96):
    c = np.bincount((np.mod(t, 86400.0) / (86400.0 / nb)).astype(int), minlength=nb).astype(float)
    from scipy.ndimage import gaussian_filter1d
    c = gaussian_filter1d(c, 4, mode="wrap")
    return c / c.mean()

STEP = dict(s=("mul", 1.3), d=("add", 0.04), tau=("add", 30.0), a=("mul", 1.3), c=("mul", 1.1), lsd=("add", 0.1), dwell=("mul", 1.5))
LIM = dict(s=(0.005, 0.6), d=(0.5, 0.99), tau=(30.0, 900.0), a=(1.0, 20.0), c=(0.3, 3.0), lsd=(0.02, 1.0), dwell=(300.0, 20000.0))

def ll(t, T, K, x, D, P, seed):
    rate = len(t) / T
    nu = x["s"] * rate
    mean_int = x["d"] * K / (rate - nu)
    sc = x["c"] * max(mean_int - x["tau"], 5.0) / x["a"]
    lS, hz, da = mg.tables(x["a"], sc)
    return mg.pf_meter(t, T, K, x["tau"], lS, hz, da, x["dwell"], x["lsd"], x["d"], nu, P, seed, D)

def search(t, T, K, x, D, P, names, frac=1.0, seed=1):
    best = ll(t, T, K, x, D, P, seed); n = 1
    for nm in names:
        kind, st = STEP[nm]
        for sign in (1, -1):
            improved = False
            while True:
                y = dict(x)
                if kind == "mul":
                    y[nm] = x[nm] * (st ** (sign * frac))
                else:
                    y[nm] = x[nm] + sign * st * frac
                y[nm] = float(np.clip(y[nm], *LIM[nm]))
                if y[nm] == x[nm]:
                    break
                v = ll(t, T, K, y, D, P, seed); n += 1
                if v > best + 1.0:
                    best, x = v, y; improved = True
                else:
                    break
            if improved:
                break
    return x, best, n

def estimate(t, T, Ks=range(2, 10), P=300):
    D = tod_shape(t)
    init = so2.fit(t, T, Ks)
    screen = {}
    nev = 0
    for K in Ks:
        v = init[K][1]
        x = dict(s=float(np.clip(v[0], .03, .4)), d=float(np.clip(v[1], .7, .97)), tau=float(v[2]), a=float(v[3]), c=1.0, lsd=0.4, dwell=2400.0)
        x, val, n = search(t, T, K, x, D, P, ["s", "d"])
        screen[K] = (val, x); nev += n
    top = sorted(screen, key=lambda k: -screen[k][0])[:3]
    res = {}
    for K in top:
        x = screen[K][1]
        for frac in (1.0, 0.5):
            x, val, n = search(t, T, K, x, D, P, ["s", "d", "tau", "a", "c", "lsd", "dwell"], frac); nev += n
        res[K] = x
    fin = {K: float(np.mean([ll(t, T, K, res[K], D, 1600, sd) for sd in (11, 12)])) for K in top}
    nev += 2 * len(top)
    b = max(fin, key=fin.get)
    return dict(K=b, x=res[b], fin=fin, screen={k: v[0] for k, v in screen.items()}, nev=nev)

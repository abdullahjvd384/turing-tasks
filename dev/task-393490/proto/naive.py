import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np, json, sys
from scipy.optimize import minimize_scalar
from sim import KT, L, mfpt

name = sys.argv[1]
dd = f"data_{name}"
meta = json.load(open(f"{dd}/meta.json"))
forces = meta["forces"]; truth = meta["truth_log10_mfpt"]
ys = [np.load(f"{dd}/y_{i}.npy") for i in range(3)]

def dwell_mfpt(y, lo=4.0, hi=8.0):
    # two-threshold assignment; mean time from entering folded (<lo) to entering unfolded (>hi)
    times = []
    for tr in y:
        state = None; t_enter = None
        for k, v in enumerate(tr):
            if v < lo and state != 0:
                state = 0; t_enter = k
            elif v > hi and state != 1:
                if state == 0: times.append(k - t_enter)
                state = 1
    return np.mean(times), len(times)

obs = []
for F, y in zip(forces, ys):
    T, n = dwell_mfpt(y)
    obs.append(np.log10(T)); print(f"F={F:.2f} dwell-T {T:.1f} (n={n}) log10 {np.log10(T):.3f} truth {truth[f'{F:.3f}']:.3f}")
Fs = np.array(forces); obs = np.array(obs)
p = np.polyfit(Fs, obs, 1)
Fc = forces[1]
targets = [Fc-2.0, Fc+2.0]
for Ft in targets:
    print(f"Bell F={Ft:.2f}: {np.polyval(p, Ft):.3f} truth {truth[f'{Ft:.3f}']:.3f} err {np.polyval(p, Ft)-truth[f'{Ft:.3f}']:+.3f}")
p2 = np.polyfit(Fs, obs, 2)
for Ft in targets:
    print(f"quad F={Ft:.2f}: err {np.polyval(p2, Ft)-truth[f'{Ft:.3f}']:+.3f}")
# Boltzmann inversion of pooled histograms + constant D matched to observed dwell T
edges = np.linspace(-1, 13, 141); xc = 0.5*(edges[1:]+edges[:-1])
Gs = []
for F, y in zip(forces, ys):
    h, _ = np.histogram(y.ravel(), edges, density=True)
    with np.errstate(divide="ignore"):
        g = -np.log(h) + F/KT*xc
    Gs.append(g)
Gs = np.array(Gs)
w = np.isfinite(Gs)
Gb = np.where(w, Gs, np.nan)
# align offsets
for i in range(3):
    m = w[i] & w[1]
    Gb[i] -= np.nanmedian(Gb[i][m] - Gb[1][m])
Gm = np.nanmean(Gb, axis=0)
ok = np.isfinite(Gm)
def Gfun(q): return np.interp(q, xc[ok], Gm[ok])
def Tconst(D, F): return mfpt(Gfun, lambda q: D*np.ones_like(q), F, 3.0, 9.0)
def loss(logD): return sum((np.log10(Tconst(np.exp(logD), F)) - o)**2 for F, o in zip(forces, obs))
r = minimize_scalar(loss, bounds=(-5, 3), method="bounded")
Dc = np.exp(r.x); print("const D fit", Dc)
for Ft in targets:
    v = np.log10(Tconst(Dc, Ft)); print(f"Boltzmann+constD F={Ft:.2f}: err {v-truth[f'{Ft:.3f}']:+.3f}")

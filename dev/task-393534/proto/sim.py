"""Prototype simulator: cascading line trips (propagation, Hawkes) + common-mode trip clusters
(exogenous, several lines within W_CM seconds) + hidden persistent weather level per region
+ diurnal shape. Continuous record of N_DAYS days.

Writes events.csv (time, region), and truth.json (A, rho, realised propagated fraction).
usage: python sim.py <spec_name> <out_dir> [--seed-offset k]
"""
import json
import sys
from pathlib import Path

import numpy as np

D = 3
DAY = 86400.0
L_CUT = 600.0

SPECS = {
    "p1": dict(seed=1, days=30, A=[[.30, .10, .00], [.10, .25, .05], [.00, .15, .30]], c=[4, 9, 6], g=[.5, .7, .6],
               m=[.0018, .0016, .0017], lev_sd=.6, dwell=1800, amp=[.8, .6, .9], peak=[15, 16, 14],
               pcm=.30, ncm=1.2, cm_mix=[[.80, .15, .05], [.15, .75, .10], [.05, .15, .80]], wcm=2.0, cm_shape="exp"),
    "p2": dict(seed=2, days=30, A=[[.45, .05, .05], [.05, .40, .10], [.10, .05, .40]], c=[3, 7, 14], g=[.4, .6, .8],
               m=[.0013, .0014, .0012], lev_sd=.55, dwell=3600, amp=[.5, .7, .4], peak=[16, 15, 17],
               pcm=.25, ncm=1.0, cm_mix=[[.70, .20, .10], [.20, .70, .10], [.10, .10, .80]], wcm=2.0, cm_shape="unif"),
    "p3": dict(seed=3, days=30, A=[[.20, .20, .00], [.05, .10, .05], [.15, .10, .25]], c=[5, 3.5, 11], g=[.6, .45, .75],
               m=[.0020, .0023, .0018], lev_sd=.65, dwell=1200, amp=[.9, .9, .7], peak=[14, 15, 16],
               pcm=.35, ncm=1.5, cm_mix=[[.85, .10, .05], [.10, .85, .05], [.05, .10, .85]], wcm=2.0, cm_shape="beta"),
}


def lomax(rng, c, g, n):
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0, 1, n) * z) ** (-1.0 / g) - 1.0)


def cm_delays(rng, shape, w, n):
    if shape == "exp":
        u = rng.uniform(0, 1, n); s = w / 3.0
        return -s * np.log(1 - u * (1 - np.exp(-w / s)))
    if shape == "unif":
        return rng.uniform(0, w, n)
    return w * rng.beta(2.0, 3.0, n)


def diurnal(tod_h, amp, peak):
    return 1.0 + amp * np.cos(2 * np.pi * (tod_h - peak) / 24.0)


def simulate(spec, rng):
    T = spec["days"] * DAY
    A = np.asarray(spec["A"], float)
    times, types, kind = [], [], []          # kind: 0 leader (background), 1 common-mode follower, 2 propagated
    for i in range(D):
        # level: Markov jump, lognormal mean 1
        ts = [0.0]
        while ts[-1] < T:
            ts.append(ts[-1] + rng.exponential(spec["dwell"]))
        ts = np.asarray(ts)
        lv = np.exp(spec["lev_sd"] * rng.normal(0, 1, len(ts)) - 0.5 * spec["lev_sd"] ** 2)
        lam_max = lv.max() * spec["m"][i] * (1 + spec["amp"][i]) * 1.0001
        n = rng.poisson(lam_max * T)
        x = np.sort(rng.uniform(0, T, n))
        reg = np.searchsorted(ts, x, side="right") - 1
        lam = lv[reg] * spec["m"][i] * diurnal((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i])
        x = x[rng.uniform(0, 1, n) < lam / lam_max]
        for t0 in x:
            times.append(t0); types.append(i); kind.append(0)
            if rng.uniform() < spec["pcm"]:
                nf = 1 + rng.poisson(spec["ncm"])
                regs = rng.choice(D, nf, p=spec["cm_mix"][i])
                for r, dl in zip(regs, cm_delays(rng, spec["cm_shape"], spec["wcm"], nf)):
                    times.append(t0 + dl); types.append(int(r)); kind.append(1)
    frontier = list(range(len(times)))
    while frontier:
        nxt = []
        for k in frontier:
            j, tk = types[k], times[k]
            for i in range(D):
                nc = rng.poisson(A[i, j])
                for dl in lomax(rng, spec["c"][j], spec["g"][j], nc):
                    if tk + dl < T:
                        times.append(tk + dl); types.append(i); kind.append(2); nxt.append(len(times) - 1)
        frontier = nxt
    times = np.round(np.asarray(times), 3); types = np.asarray(types); kind = np.asarray(kind)
    keep = times < T
    times, types, kind = times[keep], types[keep], kind[keep]
    o = np.lexsort((types, times))
    return times[o], types[o], kind[o]


def main(name, out, off=0):
    spec = SPECS[name]
    rng = np.random.default_rng(spec["seed"] + 1000 * off)
    t, c, k = simulate(spec, rng)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "events.csv", "w", newline="\n") as fh:
        fh.write("time,region\n")
        for a, b in zip(t, c):
            fh.write(f"{a:.3f},{b}\n")
    A = np.asarray(spec["A"])
    truth = dict(A=A.tolist(), rho=float(max(abs(np.linalg.eigvals(A)))),
                 f=[float((k[c == i] == 2).mean()) for i in range(D)],
                 cm_share=[float((k[c == i] == 1).mean()) for i in range(D)],
                 n=np.bincount(c, minlength=D).tolist(), days=spec["days"])
    json.dump(truth, open(out / "truth.json", "w"), indent=1)
    print(name, off, truth)


if __name__ == "__main__":
    a = sys.argv[1:]
    off = 0
    if "--seed-offset" in a:
        i = a.index("--seed-offset"); off = int(a[i + 1]); del a[i:i + 2]
    main(a[0], a[1], off)

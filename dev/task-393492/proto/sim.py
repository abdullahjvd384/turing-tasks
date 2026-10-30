"""Prototype simulator: 3-species Hawkes (truncated Lomax), hidden activity level, duty-cycled recorder.

usage: python sim.py OUTDIR NAME SEED ON PERIOD [rho_scale]
Writes OUTDIR/NAME/{calls.csv, windows.csv, truth.json}.
"""
import json
import sys
from pathlib import Path

import numpy as np

D = 3
DAY = 86400.0
N_DAYS = 30
T_END = N_DAYS * DAY
L_CUT = 600.0
BURN = 3 * 3600.0

PROTO = {
    "p1": dict(A=[[.35, .05, .10], [.10, .30, .00], [.05, .15, .25]], c=[3, 6, 4], g=[.5, .7, .6],
               m=[.0035, .0032, .0036], amp=[.7, .5, .8], peak=[15, 14, 16], level=dict(form="jump", sd=.6, tau=2700)),
    "p2": dict(A=[[.55, .05, .00], [.05, .45, .05], [.00, .05, .50]], c=[2.5, 5, 12], g=[.42, .6, .85],
               m=[.0024, .0026, .0024], amp=[.4, .6, .5], peak=[17, 16, 15], level=dict(form="logou", sd=.65, tau=3000)),
    "p3": dict(A=[[.30, .15, .00], [.20, .35, .00], [.00, .00, .00]], c=[4, 3, 8], g=[.55, .45, .7],
               m=[.0034, .0030, .0050], amp=[.9, .8, .6], peak=[14, 15, 13], level=dict(form="jump", sd=.6, tau=1600)),
}


def lomax_delays(rng, c, g, n):
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def shape(hour, amp, peak):
    return 1.0 + amp * np.cos(2.0 * np.pi * (hour - peak) / 24.0)


def level_path(rng, lev):
    sd, tau, form = lev["sd"], lev["tau"], lev["form"]
    if form == "logou":
        dt = 10.0
        n = int((T_END + BURN) / dt)
        a = np.exp(-dt / tau)
        x = np.empty(n); x[0] = sd * rng.normal()
        e = rng.normal(0.0, sd * np.sqrt(1.0 - a * a), n)
        for k in range(1, n):
            x[k] = a * x[k - 1] + e[k]
        skip = int(BURN / dt)
        return np.arange(n - skip) * dt, np.exp(x[skip:] - 0.5 * sd * sd)
    ts = [-BURN]
    while ts[-1] < T_END:
        ts.append(ts[-1] + rng.exponential(tau))
    ts = np.asarray(ts[:-1])
    lv = np.exp(sd * rng.normal(0.0, 1.0, len(ts)) - 0.5 * sd * sd)
    first = np.searchsorted(ts, 0.0, side="right") - 1
    ts, lv = ts[first:].copy(), lv[first:]
    ts[0] = 0.0
    return ts, lv


def simulate(spec, rng):
    A = np.asarray(spec["A"], float)
    times, species, cause = [], [], []
    for i in range(D):
        ts, lv = level_path(rng, spec["level"])
        lam_max = lv.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        n = rng.poisson(lam_max * T_END)
        x = np.sort(rng.uniform(0.0, T_END, n))
        reg = np.searchsorted(ts, x, side="right") - 1
        lam = lv[reg] * spec["m"][i] * shape((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i])
        keep = rng.uniform(0.0, 1.0, n) < lam / lam_max
        for t0 in x[keep]:
            times.append(t0); species.append(i); cause.append(0)
    frontier = list(range(len(times)))
    while frontier:
        nxt = []
        for k in frontier:
            j, tk = species[k], times[k]
            for i in range(D):
                nc = rng.poisson(A[i, j])
                if nc:
                    for dl in lomax_delays(rng, spec["c"][j], spec["g"][j], nc):
                        if tk + dl < T_END:
                            times.append(tk + dl); species.append(i); cause.append(1); nxt.append(len(times) - 1)
        frontier = nxt
    times = np.round(np.asarray(times), 3); species = np.asarray(species); cause = np.asarray(cause)
    o = np.lexsort((species, times))
    return times[o], species[o], cause[o]


def main():
    out, name, seed, on, period = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    spec = PROTO[name]
    rng = np.random.default_rng(seed)
    t, c, cause = simulate(spec, rng)
    ws = np.arange(0.0, T_END, period); we = np.minimum(ws + on, T_END)
    k = np.searchsorted(ws, t, side="right") - 1
    rec = (t - ws[k]) < on
    d = Path(out) / name; d.mkdir(parents=True, exist_ok=True)
    with open(d / "calls.csv", "w", newline="\n") as fh:
        fh.write("time,species\n")
        for a, b in zip(t[rec], c[rec]):
            fh.write(f"{a:.3f},{b}\n")
    with open(d / "windows.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        for a, b in zip(ws, we):
            fh.write(f"{a:.0f},{b:.0f}\n")
    A = np.asarray(spec["A"])
    f = [float((cause[rec & (c == i)] == 1).mean()) for i in range(D)]
    truth = dict(A=spec["A"], rho=float(max(abs(np.linalg.eigvals(A)))), f=f, n_true=int(len(t)),
                 n_rec=int(rec.sum()), f_all=[float((cause[c == i] == 1).mean()) for i in range(D)])
    (d / "truth.json").write_text(json.dumps(truth))
    print(name, truth)


if __name__ == "__main__":
    main()

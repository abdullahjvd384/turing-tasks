"""Prototype generator for #404444 (kill-fast bench): #393534's call model with LEVEL-MODULATED responsiveness.

Per species i (three calling species, one recorder, 30 continuous days, onset times rounded to the ms):
  * activity level L_i(t): hidden, exogenous, independent between species, form per dataset (jump, logou,
    semimarkov as in #393534), rescaled so that its time average over the recording is exactly 1;
  * exogenous calls: Cox intensity L_i(t) * m_i * s_i(hour);
  * co-evoked calls: as #393534 (stimulus of an exogenous call evokes a cluster within [0.01, 2] s);
  * responses: a call of species j at t_k adds L_i(t) * A[i, j] * g_j(t - t_k) to the intensity of species i
    (the receiver's level scales its responsiveness).  Simulated by thinning: Poisson(A[i, j] * Lmax_i)
    candidates at g_j delays, each kept with probability L_i(t) / Lmax_i.
Truth: A, rho(A), realised response share per species.
usage: python gen.py <out_dir> <spec> [offset]
"""
import json
import sys
from pathlib import Path

import numpy as np

D = 3
N_DAYS = 30
DAY = 86400.0
T_END = N_DAYS * DAY
L_CUT = 600.0
W_CM = 2.0
CM_MIN = 0.01
BURN = 3 * 3600.0


def _mix(d):
    o = (1.0 - d) / 2.0
    return [[d, o, o], [o, d, o], [o, o, d]]


SPECS = {
    "b1": dict(seed=41, A=[[.25, .05, .05], [.05, .20, .00], [.05, .10, .20]], c=[3, 6, 4], g=[.5, .7, .6],
               m=[.0019, .0018, .0020], amp=[.7, .5, .8], peak=[15, 14, 16],
               level=dict(form="jump", sd=.6, tau=2700, cap=2.4),
               cm=dict(p=.30, law="poisson", nu=1.5, mix=_mix(.75), delay="exp", scale=.5)),
    "b2": dict(seed=42, A=[[.30, .03, .00], [.03, .28, .03], [.00, .03, .30]], c=[2.5, 5, 12], g=[.42, .6, .85],
               m=[.0016, .0017, .0016], amp=[.4, .6, .5], peak=[17, 16, 15],
               level=dict(form="logou", sd=.65, tau=3000, cap=2.4),
               cm=dict(p=.30, law="geom", nmean=2.5, mix=_mix(.8), delay="unif")),
    "b3": dict(seed=43, A=[[.20, .10, .00], [.10, .25, .00], [.00, .00, .15]], c=[4, 3, 8], g=[.55, .45, .7],
               m=[.0018, .0016, .0024], amp=[.9, .8, .6], peak=[14, 15, 13],
               level=dict(form="semimarkov", sd=.6, tau=1600, cap=2.4),
               cm=dict(p=.35, law="fixed", nmax=3, mix=_mix(.6), delay="beta", a=3.0, b=2.0)),
    "b4": dict(seed=44, A=[[.15, .00, .05], [.05, .15, .00], [.00, .05, .20]], c=[5, 3, 7], g=[.6, .5, .7],
               m=[.0026, .0024, .0028], amp=[.6, .6, .6], peak=[15, 15, 15],
               level=dict(form="jump", sd=.55, tau=1500, cap=2.4),
               cm=dict(p=.40, law="poisson", nu=1.0, mix=_mix(.85), delay="exp", scale=.8)),
    "b5": dict(seed=45, A=[[.25, .08, .00], [.08, .20, .05], [.00, .10, .25]], c=[9, 2.5, 4], g=[.8, .45, .6],
               m=[.0019, .0018, .0017], amp=[.3, .7, .9], peak=[12, 18, 15],
               level=dict(form="logou", sd=.6, tau=2000, cap=2.4),
               cm=dict(p=.20, law="geom", nmean=1.8, mix=_mix(.6), delay="unif")),
    "b6": dict(seed=46, A=[[.10, .20, .00], [.00, .10, .20], [.20, .00, .10]], c=[2.2, 6, 16], g=[.45, .65, .88],
               m=[.0019, .0019, .0019], amp=[.8, .8, .8], peak=[16, 16, 16],
               level=dict(form="semimarkov", sd=.7, tau=3600, cap=2.4),
               cm=dict(p=.30, law="fixed", nmax=5, mix=_mix(.8), delay="exp", scale=.4)),
}


def lomax_delays(rng, c, g, n):
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def shape(hour, amp, peak):
    return 1.0 + amp * np.cos(2.0 * np.pi * (hour - peak) / 24.0)


def level_path(rng, lev):
    """Piecewise-constant level on [0, T_END): (breakpoints from 0, values), time average over [0, T_END] = 1."""
    sd, tau, form = lev["sd"], lev["tau"], lev["form"]
    if form == "logou":
        dt = 10.0
        n = int((T_END + BURN) / dt)
        a = np.exp(-dt / tau)
        x = np.empty(n)
        x[0] = sd * rng.normal()
        e = rng.normal(0.0, sd * np.sqrt(1.0 - a * a), n)
        for k in range(1, n):
            x[k] = a * x[k - 1] + e[k]
        skip = int(BURN / dt)
        ts, lv = np.arange(n - skip) * dt, np.exp(x[skip:])
    else:
        ts = [-BURN]
        while ts[-1] < T_END:
            ts.append(ts[-1] + (rng.exponential(tau) if form == "jump" else rng.gamma(3.0, tau / 3.0)))
        ts = np.asarray(ts[:-1])
        lv = np.exp(sd * rng.normal(0.0, 1.0, len(ts)))
        first = np.searchsorted(ts, 0.0, side="right") - 1
        ts, lv = ts[first:].copy(), lv[first:]
        ts[0] = 0.0
    lv = np.minimum(lv, lev["cap"])           # saturation: responsiveness stays subcritical
    dur = np.diff(np.r_[ts, T_END])
    lv = lv / (np.sum(lv * dur) / T_END)
    return ts, lv


def cm_count(rng, cm):
    if cm["law"] == "poisson":
        return 1 + int(rng.poisson(cm["nu"]))
    if cm["law"] == "geom":
        return int(rng.geometric(1.0 / cm["nmean"]))
    return int(rng.integers(1, cm["nmax"] + 1))


def cm_delays(rng, cm, n):
    if cm["delay"] == "exp":
        s = cm["scale"]; span = W_CM - CM_MIN
        u = rng.uniform(0.0, 1.0, n)
        x = -s * np.log(1.0 - u * (1.0 - np.exp(-span / s)))
    elif cm["delay"] == "unif":
        x = rng.uniform(0.0, W_CM - CM_MIN, n)
    else:
        x = (W_CM - CM_MIN) * rng.beta(cm["a"], cm["b"], n)
    return CM_MIN + x


def simulate(spec, rng):
    A = np.asarray(spec["A"], float)
    cm = spec["cm"]
    times, species, cause = [], [], []
    paths = []
    for i in range(D):
        ts, lv = level_path(rng, spec["level"])
        paths.append((ts, lv))
        lam_max = lv.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        n = rng.poisson(lam_max * T_END)
        x = np.sort(rng.uniform(0.0, T_END, n))
        reg = np.searchsorted(ts, x, side="right") - 1
        lam = lv[reg] * spec["m"][i] * shape((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i])
        keep = rng.uniform(0.0, 1.0, n) < lam / lam_max
        for t0 in x[keep]:
            times.append(t0); species.append(i); cause.append(0)
            if rng.uniform() < cm["p"]:
                nf = cm_count(rng, cm)
                regs = rng.choice(D, nf, p=cm["mix"][i])
                for r, dl in zip(regs, cm_delays(rng, cm, nf)):
                    if t0 + dl < T_END:
                        times.append(t0 + dl); species.append(int(r)); cause.append(1)
    lmax = [p[1].max() for p in paths]
    frontier = list(range(len(times)))
    while frontier:
        nxt = []
        for k in frontier:
            j, tk = species[k], times[k]
            for i in range(D):
                nc = rng.poisson(A[i, j] * lmax[i])
                if nc:
                    dl = lomax_delays(rng, spec["c"][j], spec["g"][j], nc)
                    u = rng.uniform(0.0, 1.0, nc)
                    tt = tk + dl
                    ts, lv = paths[i]
                    lev = lv[np.minimum(np.searchsorted(ts, tt, side="right") - 1, len(lv) - 1)]
                    for x, keep in zip(tt, u < lev / lmax[i]):
                        if keep and x < T_END:
                            times.append(x); species.append(i); cause.append(2); nxt.append(len(times) - 1)
        frontier = nxt
    times = np.round(np.asarray(times), 3); species = np.asarray(species); cause = np.asarray(cause)
    order = np.lexsort((species, times))
    return times[order], species[order], cause[order], paths


def write(out, spec, times, species, cause, paths, offset):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n"); fh.write(f"{0.0:.3f},{T_END:.3f}\n")
    with open(out / "calls.csv", "w", newline="\n") as fh:
        fh.write("time,species\n")
        for t, r in zip(times, species):
            fh.write(f"{t:.3f},{r}\n")
    A = np.asarray(spec["A"], float)
    # level on the 60-s grid (time averages per step) for diagnostics
    grid = np.arange(0.0, T_END + 1e-9, 60.0)
    lev60 = []
    for ts, lv in paths:
        cum = np.r_[0.0, np.cumsum(lv * np.diff(np.r_[ts, T_END]))]
        F = np.interp(grid, np.r_[ts, T_END], cum)
        lev60.append((np.diff(F) / 60.0).round(4).tolist())
    np.save(out / "level60.npy", np.asarray(lev60))
    rec = dict(response_matrix=A.tolist(), spectral_radius=float(max(abs(np.linalg.eigvals(A)))),
               response_fraction=[float((cause[species == i] == 2).mean()) for i in range(D)],
               coevoked_share=[float((cause[species == i] == 1).mean()) for i in range(D)],
               n_calls=int(len(times)), n_by_species=np.bincount(species, minlength=D).tolist(),
               level_cv=[float(np.std(l) / np.mean(l)) for l in lev60],
               level_max=[float(p[1].max()) for p in paths],
               rho_max=float(max(abs(np.linalg.eigvals(np.diag([p[1].max() for p in paths]) @ A)))), seed=spec["seed"], offset=offset)
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    return rec


if __name__ == "__main__":
    out, name = sys.argv[1], sys.argv[2]
    off = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    spec = SPECS[name]
    tm, sp, ca, paths = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * off))
    rec = write(out, spec, tm, sp, ca, paths, off)
    print(name, rec["n_calls"], rec["n_by_species"], "rho", round(rec["spectral_radius"], 3),
          "f", np.round(rec["response_fraction"], 3), "cv", np.round(rec["level_cv"], 3),
          "Lmax", np.round(rec["level_max"], 2), "rho_max", round(rec["rho_max"], 3))

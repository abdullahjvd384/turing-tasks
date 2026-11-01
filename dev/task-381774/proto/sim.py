"""Prototype generator for #381774: #393534's model plus an UNRECORDED fourth species (index 3).

The fourth species' calls form a homogeneous Poisson process (rate mu_u per s); they are never evoked and
never recorded, but each evokes Poisson(B[i]) calls of recorded species i at truncated-Lomax delays
(c_u, g_u). Those evoked calls are responses (cause 3) and evoke responses themselves by A.

usage: python sim.py OUT_DIR NAME [OFFSET]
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
    "p1": dict(seed=11, A=[[.35, .05, .10], [.10, .30, .00], [.05, .15, .25]], c=[3, 6, 4], g=[.5, .7, .6],
               m=[.0010, .0009, .0011], amp=[.7, .5, .8], peak=[15, 14, 16],
               level=dict(form="jump", sd=.6, tau=2700),
               cm=dict(p=.30, law="poisson", nu=1.5, mix=_mix(.75), delay="exp", scale=.5),
               un=dict(mu=.0015, B=[.7, .5, .8], c=5, g=.6)),
    "p2": dict(seed=12, A=[[.15, .00, .05], [.05, .15, .00], [.00, .05, .20]], c=[5, 3, 7], g=[.6, .5, .7],
               m=[.0019, .0017, .0021], amp=[.6, .6, .6], peak=[15, 15, 15],
               level=dict(form="logou", sd=.55, tau=2000),
               cm=dict(p=.30, law="geom", nmean=2.0, mix=_mix(.8), delay="unif"),
               un=dict(mu=.0018, B=[.5, .8, .4], c=8, g=.5)),
    "p3": dict(seed=13, A=[[.05, .40, .00], [.00, .05, .40], [.40, .00, .05]], c=[2.2, 6, 16], g=[.45, .65, .88],
               m=[.0011, .0011, .0011], amp=[.8, .8, .8], peak=[16, 16, 16],
               level=dict(form="semimarkov", sd=.65, tau=3000),
               cm=dict(p=.30, law="fixed", nmax=4, mix=_mix(.8), delay="exp", scale=.4),
               un=dict(mu=.0012, B=[.9, .6, .7], c=4, g=.7)),
    "p4": dict(seed=14, A=[[.55, .05, .00], [.05, .45, .05], [.00, .05, .50]], c=[2.5, 5, 12], g=[.42, .6, .85],
               m=[.0008, .0009, .0008], amp=[.4, .6, .5], peak=[17, 16, 15],
               level=dict(form="logou", sd=.65, tau=3000),
               cm=dict(p=.30, law="geom", nmean=2.5, mix=_mix(.8), delay="unif"),
               un=dict(mu=.0014, B=[.6, .6, .6], c=15, g=.45)),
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
        x = np.empty(n)
        x[0] = sd * rng.normal()
        e = rng.normal(0.0, sd * np.sqrt(1.0 - a * a), n)
        for k in range(1, n):
            x[k] = a * x[k - 1] + e[k]
        skip = int(BURN / dt)
        return np.arange(n - skip) * dt, np.exp(x[skip:] - 0.5 * sd * sd)
    ts = [-BURN]
    while ts[-1] < T_END:
        ts.append(ts[-1] + (rng.exponential(tau) if form == "jump" else rng.gamma(3.0, tau / 3.0)))
    ts = np.asarray(ts[:-1])
    lv = np.exp(sd * rng.normal(0.0, 1.0, len(ts)) - 0.5 * sd * sd)
    first = np.searchsorted(ts, 0.0, side="right") - 1
    ts, lv = ts[first:].copy(), lv[first:]
    ts[0] = 0.0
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
    cm = spec["cm"]; un = spec["un"]
    times, species, cause = [], [], []   # 0 exogenous, 1 co-evoked, 2 response to recorded, 3 response to unrecorded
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
            if rng.uniform() < cm["p"]:
                nf = cm_count(rng, cm)
                regs = rng.choice(D, nf, p=cm["mix"][i])
                for r, dl in zip(regs, cm_delays(rng, cm, nf)):
                    if t0 + dl < T_END:
                        times.append(t0 + dl); species.append(int(r)); cause.append(1)
    nu = rng.poisson(un["mu"] * T_END)
    tu = np.sort(rng.uniform(0.0, T_END, nu))
    for tk in tu:
        for i in range(D):
            nc = rng.poisson(un["B"][i])
            if nc:
                for dl in lomax_delays(rng, un["c"], un["g"], nc):
                    if tk + dl < T_END:
                        times.append(tk + dl); species.append(i); cause.append(3)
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
                            times.append(tk + dl); species.append(i); cause.append(2); nxt.append(len(times) - 1)
        frontier = nxt
    times = np.round(np.asarray(times), 3); species = np.asarray(species); cause = np.asarray(cause)
    order = np.lexsort((species, times))
    return times[order], species[order], cause[order], len(tu)


def truth_record(spec, times, species, cause, n_un):
    A = np.asarray(spec["A"], float)
    return {
        "response_matrix": A.tolist(),
        "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A)))),
        "response_fraction": [float((cause[species == i] >= 2).mean()) for i in range(D)],
        "unrecorded_share": [float((cause[species == i] == 3).mean()) for i in range(D)],
        "coevoked_share": [float((cause[species == i] == 1).mean()) for i in range(D)],
        "n_calls": int(len(times)), "n_by_species": np.bincount(species, minlength=D).tolist(), "n_unrecorded": n_un,
        "spec": spec,
    }


def write_dataset(folder, times, species):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        fh.write(f"{0.0:.3f},{T_END:.3f}\n")
    with open(folder / "calls.csv", "w", newline="\n") as fh:
        fh.write("time,species\n")
        for t, r in zip(times, species):
            fh.write(f"{t:.3f},{r}\n")


if __name__ == "__main__":
    out, name = Path(sys.argv[1]), sys.argv[2]
    off = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    spec = SPECS[name]
    t, s, c, nu = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * off))
    write_dataset(out, t, s)
    rec = truth_record(spec, t, s, c, nu)
    (out / "truth.json").write_text(json.dumps(rec, indent=1))
    print(name, rec["n_calls"], rec["n_by_species"], "rho", round(rec["spectral_radius"], 3),
          "f", np.round(rec["response_fraction"], 3), "un", np.round(rec["unrecorded_share"], 3),
          "co", np.round(rec["coevoked_share"], 3))

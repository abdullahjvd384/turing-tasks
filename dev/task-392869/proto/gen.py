"""Prototype generator (task 392869): #393492's trade model with ROLE-DEPENDENT responses.

A primary trade (first trade of a decision) of instrument j evokes Poisson(BP[i, j]) decisions on instrument i,
a follow-on trade (a further trade of a burst) evokes Poisson(BL[i, j]); BL <= BP entrywise. Everything else
(bursts after every primary trade with cause inheritance, hidden activity level, truncated Lomax delays) as in
#393492. Truth: BP, BL, K = BP + BL C (decisions evoked directly by the trades of one decision, C[k, j] = expected
follow-on trades on k of a decision whose primary trade is on j), R = rho(K), realised endogenous fractions.

usage: python gen.py <out_dir> <spec> [offset]
"""
import json
import sys
from pathlib import Path

import numpy as np

D = 3
DAY = 86400.0
T_END = 30 * DAY
L_CUT = 600.0
BURST_MIN, BURST_MAX = 0.01, 2.0
BURN = 3 * 3600.0


def mixm(d):
    o = (1.0 - d) / 2.0
    return [[d, o, o], [o, d, o], [o, o, d]]


SPECS = {
    "b1": dict(seed=71, BP=[[.32, .08, .00], [.08, .26, .05], [.00, .12, .30]],
               BL=[[.08, .03, .00], [.03, .06, .02], [.00, .05, .09]], c=[4, 9, 6], g=[.5, .7, .6],
               m=[.0011, .0010, .0011], amp=[.6, .4, .7], peak=[15, 16, 14], level=dict(form="jump", sd=.6, tau=1800),
               burst=dict(p=.25, law="poisson", nu=2.0, mix=mixm(.8), delay="exp", scale=.6)),
    "b2": dict(seed=72, BP=[[.38, .05, .05], [.05, .34, .08], [.08, .05, .34]],
               BL=[[.06, .02, .03], [.02, .10, .03], [.04, .01, .05]], c=[3, 7, 14], g=[.4, .6, .8],
               m=[.0008, .0009, .0008], amp=[.5, .7, .4], peak=[16, 15, 17], level=dict(form="logou", sd=.55, tau=2400),
               burst=dict(p=.20, law="geom", nmean=3.0, mix=mixm(.7), delay="unif")),
    "b3": dict(seed=73, BP=[[.24, .16, .00], [.06, .14, .06], [.12, .08, .26]],
               BL=[[.10, .05, .00], [.03, .04, .02], [.03, .04, .08]], c=[5, 3.5, 11], g=[.6, .45, .75],
               m=[.0013, .0014, .0012], amp=[.9, .9, .7], peak=[14, 15, 16], level=dict(form="semimarkov", sd=.65, tau=2000),
               burst=dict(p=.30, law="fixed", nmax=5, mix=mixm(.85), delay="beta", a=2.0, b=3.0)),
    "b4": dict(seed=74, BP=[[.30, .04, .08], [.08, .28, .00], [.04, .12, .22]],
               BL=[[.12, .02, .02], [.02, .05, .00], [.02, .03, .10]], c=[3, 6, 4], g=[.5, .7, .6],
               m=[.0010, .0010, .0011], amp=[.7, .5, .8], peak=[15, 14, 16], level=dict(form="jump", sd=.6, tau=2700),
               burst=dict(p=.25, law="poisson", nu=2.0, mix=mixm(.75), delay="exp", scale=.5)),
}


def lomax(rng, c, g, n):
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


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
        ts.append(ts[-1] + (rng.exponential(tau) if form == "jump" else rng.gamma(3.0, tau / 3.0)))
    ts = np.asarray(ts[:-1])
    lv = np.exp(sd * rng.normal(0.0, 1.0, len(ts)) - 0.5 * sd * sd)
    first = np.searchsorted(ts, 0.0, side="right") - 1
    ts, lv = ts[first:].copy(), lv[first:]
    ts[0] = 0.0
    return ts, lv


def n_further(rng, bl):
    if bl["law"] == "poisson":
        return 1 + int(rng.poisson(bl["nu"]))
    if bl["law"] == "geom":
        return int(rng.geometric(1.0 / bl["nmean"]))
    return int(rng.integers(1, bl["nmax"] + 1))


def mean_further(bl):
    return {"poisson": 1.0 + bl.get("nu", 0.0), "geom": bl.get("nmean", 0.0), "fixed": (1.0 + bl.get("nmax", 0)) / 2.0}[bl["law"]]


def further_delays(rng, bl, n):
    span = BURST_MAX - BURST_MIN
    if bl["delay"] == "exp":
        s = bl["scale"]
        x = -s * np.log(1.0 - rng.uniform(0.0, 1.0, n) * (1.0 - np.exp(-span / s)))
    elif bl["delay"] == "unif":
        x = rng.uniform(0.0, span, n)
    else:
        x = span * rng.beta(bl["a"], bl["b"], n)
    return BURST_MIN + x


def simulate(spec, rng):
    """role: 0 primary, 1 follow-on; endo: 0/1; parent index (-1 for exogenous)."""
    BP = np.asarray(spec["BP"], float); BL = np.asarray(spec["BL"], float)
    bl = spec["burst"]
    T, I, ROLE, ENDO, PAR = [], [], [], [], []

    def decision(t0, i, endo, parent):
        T.append(t0); I.append(i); ROLE.append(0); ENDO.append(endo); PAR.append(parent)
        if rng.uniform() < bl["p"]:
            nf = n_further(rng, bl)
            for r, dl in zip(rng.choice(D, nf, p=bl["mix"][i]), further_delays(rng, bl, nf)):
                if t0 + dl < T_END:
                    T.append(t0 + dl); I.append(int(r)); ROLE.append(1); ENDO.append(endo); PAR.append(parent)

    for i in range(D):
        ts, lv = level_path(rng, spec["level"])
        lam_max = lv.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        x = np.sort(rng.uniform(0.0, T_END, rng.poisson(lam_max * T_END)))
        lam = lv[np.searchsorted(ts, x, side="right") - 1] * spec["m"][i] * (
            1.0 + spec["amp"][i] * np.cos(2.0 * np.pi * ((x % DAY) / 3600.0 - spec["peak"][i]) / 24.0))
        for t0 in x[rng.uniform(0.0, 1.0, len(x)) < lam / lam_max]:
            decision(t0, i, 0, -1)
    frontier = list(range(len(T)))
    while frontier:
        nxt = []
        for k in frontier:
            j, tk = I[k], T[k]
            Bm = BL if ROLE[k] else BP
            for i in range(D):
                nc = rng.poisson(Bm[i, j])
                if nc:
                    for dl in lomax(rng, spec["c"][j], spec["g"][j], nc):
                        if tk + dl < T_END:
                            n0 = len(T)
                            decision(tk + dl, i, 1, k)
                            nxt.extend(range(n0, len(T)))
        frontier = nxt
    t = np.round(np.asarray(T), 3); inst = np.asarray(I); role = np.asarray(ROLE); endo = np.asarray(ENDO)
    par = np.asarray(PAR)
    prole = np.where(par >= 0, role[np.maximum(par, 0)], -1)
    o = np.lexsort((inst, t))
    return t[o], inst[o], role[o], endo[o], prole[o]


def truth(spec, t, inst, role, endo, prole):
    bl = spec["burst"]
    BP = np.asarray(spec["BP"], float); BL = np.asarray(spec["BL"], float)
    C = bl["p"] * mean_further(bl) * np.asarray(bl["mix"], float).T     # C[k, j]: follow-ons on k per j-decision
    Kd = BP + BL @ C
    Bbar = None
    ev = (role == 0) & (endo == 1)
    return {"BP": BP.tolist(), "BL": BL.tolist(), "C": C.round(12).tolist(), "K": Kd.round(12).tolist(),
            "R": round(float(max(abs(np.linalg.eigvals(Kd)))), 12),
            "f": [float(endo[inst == i].mean()) for i in range(D)],
            "followon_share_trades": [float((role[inst == i] == 1).mean()) for i in range(D)],
            "followon_parent_share": float((prole[ev] == 1).mean()),
            "n_trades": int(len(t)), "n_by_inst": np.bincount(inst, minlength=D).tolist(), "spec": spec}


def write(folder, t, inst):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n0.000,%.3f\n" % T_END)
    with open(folder / "trades.csv", "w", newline="\n") as fh:
        fh.write("time,instrument\n")
        fh.write("".join(f"{a:.3f},{b}\n" for a, b in zip(t, inst)))


if __name__ == "__main__":
    out, name = Path(sys.argv[1]), sys.argv[2]
    off = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    spec = SPECS[name]
    res = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * off))
    write(out, res[0], res[1])
    tr = truth(spec, *res)
    with open(out / "truth.json", "w", newline="\n") as fh:
        json.dump(tr, fh, indent=1)
    print(name, tr["n_trades"], "R=%.3f" % tr["R"], "f=", np.round(tr["f"], 3), "fo=", np.round(tr["followon_share_trades"], 3),
          "fo_par=%.3f" % tr["followon_parent_share"])

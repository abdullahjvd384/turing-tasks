"""Kill-fast bench generator (task 390027): #393492's model (bursts after every decision with cause inheritance,
hidden activity level, truncated-Lomax evocation, one response matrix B for every trade) plus unobserved COMMON
SHOCKS: shock times form a homogeneous Poisson process of rate nu; each shock triggers one exogenous decision on
each instrument of a random set S (|S| >= 2, law pi), the decision on instrument i at shock time + D_i, D_i iid from
one lag law on [0, W]. Shock decisions are ordinary exogenous decisions (they may burst and they evoke).

usage: python gen.py <out_dir> <spec> [seed_offset]
"""
import json
import sys
from pathlib import Path

import numpy as np

NI = 3
DAY_S = 86400.0
RECORD_S = 30 * DAY_S
DELAY_MAX = 600.0
FOLLOW_LO, FOLLOW_HI = 0.01, 2.0
WARMUP_S = 3 * 3600.0
SUBSETS = [(0, 1), (0, 2), (1, 2), (0, 1, 2)]


def leg_matrix(stay):
    off = (1.0 - stay) / 2.0
    return [[stay if a == b else off for b in range(NI)] for a in range(NI)]


SPECS = {
    "b1": dict(seed=71, B=[[.24, .06, .02], [.05, .20, .04], [.02, .08, .22]], c=[3, 6, 4], g=[.5, .7, .6],
               m=[.0011, .0011, .0012], amp=[.7, .5, .8], peak=[15, 14, 16], level=dict(form="jump", sd=.6, tau=2700),
               burst=dict(p=.25, law="poisson", nu=2.0, mix=leg_matrix(.75), delay="exp", scale=.5),
               shock=dict(nu=.0006, pi=[.3, .2, .2, .3], W=5.0, lag="exp", scale=1.2)),
    "b2": dict(seed=72, B=[[.30, .03, .00], [.04, .28, .03], [.00, .03, .30]], c=[2.5, 5, 12], g=[.42, .6, .85],
               m=[.0012, .0013, .0012], amp=[.4, .6, .5], peak=[17, 16, 15], level=dict(form="logou", sd=.65, tau=3000),
               burst=dict(p=.22, law="geom", nmean=2.8, mix=leg_matrix(.8), delay="unif"),
               shock=dict(nu=.0008, pi=[.25, .25, .25, .25], W=5.0, lag="unif")),
    "b3": dict(seed=73, B=[[.18, .10, .00], [.12, .20, .00], [.03, .03, .16]], c=[4, 3, 8], g=[.55, .45, .7],
               m=[.0011, .0010, .0014], amp=[.9, .8, .6], peak=[14, 15, 13], level=dict(form="semimarkov", sd=.6, tau=1600),
               burst=dict(p=.20, law="fixed", nmax=6, mix=leg_matrix(.6), delay="beta", a=3.0, b=2.0),
               shock=dict(nu=.0007, pi=[.5, .1, .1, .3], W=5.0, lag="beta", a=1.5, b=3.0)),
    "b4": dict(seed=74, B=[[.20, .04, .05], [.05, .18, .02], [.02, .06, .20]], c=[9, 2.5, 4], g=[.8, .45, .6],
               m=[.0012, .0012, .0012], amp=[.3, .7, .9], peak=[12, 18, 15], level=dict(form="logou", sd=.6, tau=2000),
               burst=dict(p=.25, law="geom", nmean=3.2, mix=leg_matrix(.7), delay="unif"),
               shock=dict(nu=.0007, pi=[.2, .3, .2, .3], W=10.0, lag="exp", scale=3.0)),
}


def lomax_delay(rng, c, g, n):
    z = 1.0 - (1.0 + DELAY_MAX / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def activity_level(rng, lev):
    sd, tau = lev["sd"], lev["tau"]
    if lev["form"] == "logou":
        dt = 10.0
        n = int((RECORD_S + WARMUP_S) / dt)
        rho = np.exp(-dt / tau)
        x = np.empty(n); x[0] = sd * rng.normal()
        shocks = rng.normal(0.0, sd * np.sqrt(1.0 - rho * rho), n)
        for k in range(1, n):
            x[k] = rho * x[k - 1] + shocks[k]
        skip = int(WARMUP_S / dt)
        return np.arange(n - skip) * dt, np.exp(x[skip:] - 0.5 * sd * sd)
    starts = [-WARMUP_S]
    while starts[-1] < RECORD_S:
        gap = rng.exponential(tau) if lev["form"] == "jump" else rng.gamma(3.0, tau / 3.0)
        starts.append(starts[-1] + gap)
    starts = np.asarray(starts[:-1])
    vals = np.exp(sd * rng.normal(0.0, 1.0, len(starts)) - 0.5 * sd * sd)
    k0 = np.searchsorted(starts, 0.0, side="right") - 1
    starts, vals = starts[k0:].copy(), vals[k0:]
    starts[0] = 0.0
    return starts, vals


def followon_count(rng, law):
    if law["law"] == "poisson":
        return 1 + int(rng.poisson(law["nu"]))
    if law["law"] == "geom":
        return int(rng.geometric(1.0 / law["nmean"]))
    return int(rng.integers(1, law["nmax"] + 1))


def followon_mean(law):
    if law["law"] == "poisson":
        return 1.0 + law["nu"]
    if law["law"] == "geom":
        return float(law["nmean"])
    return (1.0 + law["nmax"]) / 2.0


def window_draw(rng, law, lo, hi, n):
    span = hi - lo
    if law["delay" if "delay" in law else "lag"] == "exp":
        s = law["scale"]
        x = -s * np.log(1.0 - rng.uniform(0.0, 1.0, n) * (1.0 - np.exp(-span / s)))
    elif law.get("delay", law.get("lag")) == "unif":
        x = rng.uniform(0.0, span, n)
    else:
        x = span * rng.beta(law["a"], law["b"], n)
    return lo + x


def simulate(spec, rng):
    B = np.asarray(spec["B"], float)
    law = spec["burst"]; sh = spec["shock"]
    tt, ii, endo, kind = [], [], [], []      # kind: 0 background, 1 shock decision, 2 evoked (primary or follow-on)

    def execute(t0, i, cause, k):
        tt.append(t0); ii.append(i); endo.append(cause); kind.append(k)
        if rng.uniform() < law["p"]:
            n = followon_count(rng, law)
            legs = rng.choice(NI, n, p=law["mix"][i])
            for leg, dl in zip(legs, window_draw(rng, law, FOLLOW_LO, FOLLOW_HI, n)):
                if t0 + dl < RECORD_S:
                    tt.append(t0 + dl); ii.append(int(leg)); endo.append(cause); kind.append(k)

    for i in range(NI):
        starts, vals = activity_level(rng, spec["level"])
        top = vals.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        cand = np.sort(rng.uniform(0.0, RECORD_S, rng.poisson(top * RECORD_S)))
        hour = (cand % DAY_S) / 3600.0
        lam = (vals[np.searchsorted(starts, cand, side="right") - 1] * spec["m"][i]
               * (1.0 + spec["amp"][i] * np.cos(2.0 * np.pi * (hour - spec["peak"][i]) / 24.0)))
        for t0 in cand[rng.uniform(0.0, 1.0, len(cand)) < lam / top]:
            execute(t0, i, 0, 0)
    W = sh["W"]
    taus = np.sort(rng.uniform(-W, RECORD_S, rng.poisson(sh["nu"] * (RECORD_S + W))))
    nshock_dec = 0
    for tau in taus:
        S = SUBSETS[rng.choice(4, p=sh["pi"])]
        for i, d in zip(S, window_draw(rng, sh, 0.0, W, len(S))):
            if 0.0 <= tau + d < RECORD_S:
                execute(tau + d, i, 0, 1); nshock_dec += 1
    gen = list(range(len(tt)))
    while gen:
        nxt = []
        for k in gen:
            j, tk = ii[k], tt[k]
            for i in range(NI):
                nk = rng.poisson(B[i, j])
                if nk:
                    for dl in lomax_delay(rng, spec["c"][j], spec["g"][j], nk):
                        if tk + dl < RECORD_S:
                            first = len(tt)
                            execute(tk + dl, i, 1, 2)
                            nxt.extend(range(first, len(tt)))
        gen = nxt
    t = np.round(np.asarray(tt), 3)
    inst = np.asarray(ii); endo = np.asarray(endo); kind = np.asarray(kind)
    o = np.lexsort((inst, t))
    return t[o], inst[o], endo[o], kind[o], nshock_dec


def truth(spec, t, inst, endo, kind, nshock_dec):
    law = spec["burst"]
    B = np.asarray(spec["B"], float)
    C = law["p"] * followon_mean(law) * np.asarray(law["mix"], float).T
    K = B @ (np.eye(NI) + C)
    return {"B": B.tolist(), "R": float(np.max(np.abs(np.linalg.eigvals(K)))),
            "f": [float(endo[inst == i].mean()) for i in range(NI)],
            "shock_trade_share": [float((kind[inst == i] == 1).mean()) for i in range(NI)],
            "n_trades": int(len(t)), "n_shock_decisions": int(nshock_dec), "spec": spec}


if __name__ == "__main__":
    out, name = Path(sys.argv[1]), sys.argv[2]
    off = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    spec = SPECS[name]
    sim = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * off))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n0.000,%.3f\n" % RECORD_S)
    with open(out / "trades.csv", "w", newline="\n") as fh:
        fh.write("time,instrument\n" + "".join(f"{a:.3f},{b}\n" for a, b in zip(sim[0], sim[1])))
    tr = truth(spec, *sim)
    with open(out / "truth.json", "w", newline="\n") as fh:
        json.dump(tr, fh, indent=1)
    print(name, tr["n_trades"], "R=%.3f" % tr["R"], "f=", np.round(tr["f"], 3), "shock share",
          np.round(tr["shock_trade_share"], 3))

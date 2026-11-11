"""Kill-fast bench generator (task 404404): #393492's model (bursts with cause inheritance, hidden level) + trade
sides: every decision buys or sells (all its trades share its side); exogenous sides fair coins; a trade on j with
side s evokes Poisson(S[i][j]) decisions on i with side s and Poisson(O[i][j]) with the opposite side; the recorded
side of every trade is the true side flipped independently with probability eps[instrument].

usage: python gen.py <spec> <out_dir> [seed_offset]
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


def leg_matrix(stay):
    off = (1.0 - stay) / 2.0
    return [[stay if a == b else off for b in range(NI)] for a in range(NI)]


SPECS = {
    "b1": dict(seed=4401, S=[[0.220, 0.050, 0.000], [0.040, 0.180, 0.030], [0.000, 0.070, 0.200]],
               O=[[0.070, 0.010, 0.010], [0.010, 0.060, 0.010], [0.010, 0.020, 0.060]], eps=[0.12, 0.18, 0.15],
               cS=[8, 12, 10], gS=[.5, .6, .55], cO=[2, 2.5, 2.2], gO=[.85, .8, .9],
               m=[0.0011, 0.0010, 0.0011], amp=[.6, .4, .7], peak=[15, 16, 14],
               level=dict(form="jump", sd=.65, tau=1800),
               burst=dict(p=.25, law="poisson", nu=1.0, mix=leg_matrix(.8), delay="exp", scale=.6)),
    "b2": dict(seed=4402, S=[[0.180, 0.030, 0.030], [0.020, 0.200, 0.040], [0.040, 0.020, 0.170]],
               O=[[0.090, 0.010, 0.010], [0.010, 0.070, 0.020], [0.020, 0.010, 0.080]], eps=[0.20, 0.10, 0.14],
               cS=[6, 15, 9], gS=[.45, .6, .5], cO=[2.5, 2, 3], gO=[.9, .75, .85],
               m=[0.0011, 0.0012, 0.0011], amp=[.5, .7, .4], peak=[16, 15, 17],
               level=dict(form="logou", sd=.6, tau=2400),
               burst=dict(p=.20, law="geom", nmean=2.0, mix=leg_matrix(.7), delay="beta", a=4.0, b=1.5)),
    "b3": dict(seed=4403, S=[[0.150, 0.090, 0.000], [0.040, 0.120, 0.040], [0.080, 0.040, 0.180]],
               O=[[0.050, 0.020, 0.000], [0.010, 0.050, 0.010], [0.010, 0.010, 0.040]], eps=[0.08, 0.15, 0.20],
               cS=[5, 4, 9], gS=[.6, .45, .75], cO=[3, 2.5, 4], gO=[.7, .6, .8],
               m=[0.0010, 0.0011, 0.0009], amp=[.9, .9, .7], peak=[14, 15, 16],
               level=dict(form="semimarkov", sd=.7, tau=2000),
               burst=dict(p=.30, law="fixed", nmax=3, mix=leg_matrix(.85), delay="exp", scale=.3)),
    "b4": dict(seed=4404, S=[[0.200, 0.040, 0.020], [0.050, 0.160, 0.000], [0.020, 0.060, 0.190]],
               O=[[0.100, 0.020, 0.000], [0.020, 0.080, 0.010], [0.000, 0.020, 0.090]], eps=[0.16, 0.16, 0.10],
               cS=[10, 8, 14], gS=[.4, .5, .45], cO=[2, 2, 2.5], gO=[.9, .85, .9],
               m=[0.0011, 0.0011, 0.0011], amp=[.6, .6, .6], peak=[15, 15, 15],
               level=dict(form="jump", sd=.7, tau=1500),
               burst=dict(p=.25, law="poisson", nu=0.8, mix=leg_matrix(.75), delay="unif")),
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
        x = np.empty(n)
        x[0] = sd * rng.normal()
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


def window_draw(rng, kind, law, lo, hi, n):
    span = hi - lo
    if kind == "exp":
        s = law["scale"]
        x = -s * np.log(1.0 - rng.uniform(0.0, 1.0, n) * (1.0 - np.exp(-span / s)))
    elif kind == "unif":
        x = rng.uniform(0.0, span, n)
    else:
        x = span * rng.beta(law["a"], law["b"], n)
    return lo + x


def simulate(spec, rng):
    S = np.asarray(spec["S"], float); O = np.asarray(spec["O"], float)
    law = spec["burst"]
    tt, ii, endo, side = [], [], [], []

    def execute(t0, i, cause, sg):
        tt.append(t0); ii.append(i); endo.append(cause); side.append(sg)
        if rng.uniform() < law["p"]:
            n = followon_count(rng, law)
            legs = rng.choice(NI, n, p=law["mix"][i])
            for leg, dl in zip(legs, window_draw(rng, law["delay"], law, FOLLOW_LO, FOLLOW_HI, n)):
                if t0 + dl < RECORD_S:
                    tt.append(t0 + dl); ii.append(int(leg)); endo.append(cause); side.append(sg)

    for i in range(NI):
        starts, vals = activity_level(rng, spec["level"])
        top = vals.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        cand = np.sort(rng.uniform(0.0, RECORD_S, rng.poisson(top * RECORD_S)))
        hour = (cand % DAY_S) / 3600.0
        lam = (vals[np.searchsorted(starts, cand, side="right") - 1] * spec["m"][i]
               * (1.0 + spec["amp"][i] * np.cos(2.0 * np.pi * (hour - spec["peak"][i]) / 24.0)))
        for t0 in cand[rng.uniform(0.0, 1.0, len(cand)) < lam / top]:
            execute(t0, i, 0, 1 if rng.uniform() < 0.5 else -1)
    gen = list(range(len(tt)))
    while gen:
        nxt = []
        for k in gen:
            j, tk, sk = ii[k], tt[k], side[k]
            for i in range(NI):
                for rate, sg, cc, gg in ((S[i, j], sk, spec["cS"][j], spec["gS"][j]), (O[i, j], -sk, spec["cO"][j], spec["gO"][j])):
                    nk = rng.poisson(rate)
                    if nk:
                        for dl in lomax_delay(rng, cc, gg, nk):
                            if tk + dl < RECORD_S:
                                first = len(tt)
                                execute(tk + dl, i, 1, sg)
                                nxt.extend(range(first, len(tt)))
        gen = nxt
    t = np.round(np.asarray(tt), 3)
    inst = np.asarray(ii); endo = np.asarray(endo); side = np.asarray(side)
    flip = rng.uniform(0.0, 1.0, len(t)) < np.asarray(spec["eps"])[inst]
    obs = np.where(flip, -side, side)
    order = np.lexsort((inst, t))
    return t[order], inst[order], obs[order], endo[order], side[order], flip[order]


def composition(spec):
    law = spec["burst"]
    return law["p"] * followon_mean(law) * np.asarray(law["mix"], float).T


def radius(M):
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def expected(spec):
    S = np.asarray(spec["S"]); O = np.asarray(spec["O"]); C = composition(spec)
    K = (S + O) @ (np.eye(NI) + C)
    dec = np.linalg.solve(np.eye(NI) - K, np.asarray(spec["m"]) * RECORD_S)
    return (np.eye(NI) + C) @ dec, radius(K), radius((S - O) @ (np.eye(NI) + C))


def main(name, out, off=0):
    spec = SPECS[name]
    t, inst, obs, endo, side, flip = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * off))
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "record.csv", "w", newline="\n") as fh:
        fh.write(f"start,end\n0.000,{RECORD_S:.3f}\n")
    with open(out / "trades.csv", "w", newline="\n") as fh:
        fh.write("time,instrument,side\n")
        fh.write("".join(f"{a:.3f},{b},{'buy' if c > 0 else 'sell'}\n" for a, b, c in zip(t, inst, obs)))
    S = np.asarray(spec["S"]); O = np.asarray(spec["O"]); C = composition(spec)
    truth = {"same_side_response": S.tolist(), "opposite_side_response": O.tolist(),
             "imbalance_reflexivity": round(radius((S - O) @ (np.eye(NI) + C)), 12),
             "reflexivity": round(radius((S + O) @ (np.eye(NI) + C)), 12),
             "endogenous_fraction": [float(endo[inst == i].mean()) for i in range(NI)],
             "eps": spec["eps"], "eps_realised": [float(flip[inst == i].mean()) for i in range(NI)],
             "n_trades": int(len(t)), "C": C.tolist()}
    with open(out / "truth.json", "w") as fh:
        json.dump(truth, fh, indent=1)
    print(name, off, len(t), truth["imbalance_reflexivity"], truth["reflexivity"], np.round(truth["endogenous_fraction"], 3))


if __name__ == "__main__":
    if sys.argv[1] == "--expected":
        for k, s in SPECS.items():
            tr, R, Ri = expected(s)
            print(k, tr.round(), tr.sum().round(), round(R, 3), round(Ri, 3))
        sys.exit()
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)

"""Prototype simulator: 3-type Hawkes with bursts after EVERY primary event (cause inheritance).

Primary events: exogenous (Cox: level x daily shape) or responses (every event of type j evokes
Poisson(At[i, j]) primary responses of type i at truncated-Lomax delays). Every primary event leads, with
probability p, a burst of n >= 1 followers within (0.01, 2] s (types from mix[leader type]); followers do not
lead bursts but evoke responses like every event. Followers inherit the cause of their leader.
Truth: A = (I + M) At, M[i, k] = p E[n] mix[k][i]; realised share of response events (primary responses and
followers of response leaders) per type.

usage: python sim_b.py OUTDIR NAME SEED
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "proto"))
from sim import D, DAY, T_END, L_CUT, level_path, lomax_delays, shape  # noqa: E402

W_CM = 2.0
CM_MIN = 0.01


def _mix(d):
    o = (1.0 - d) / 2.0
    return [[d, o, o], [o, d, o], [o, o, d]]


PROTO = {
    "b1": dict(At=[[.25, .04, .07], [.07, .22, .00], [.04, .11, .18]], c=[3, 6, 4], g=[.5, .7, .6],
               m=[.0015, .0014, .0016], amp=[.7, .5, .8], peak=[15, 14, 16], level=dict(form="jump", sd=.6, tau=2700),
               cm=dict(p=.30, law="poisson", nu=1.2, mix=_mix(.75), delay="exp", scale=.5)),
    "b2": dict(At=[[.40, .04, .00], [.04, .32, .04], [.00, .04, .36]], c=[2.5, 5, 12], g=[.42, .6, .85],
               m=[.0010, .0011, .0010], amp=[.4, .6, .5], peak=[17, 16, 15], level=dict(form="logou", sd=.65, tau=3000),
               cm=dict(p=.25, law="geom", nmean=2.2, mix=_mix(.8), delay="unif")),
    "b3": dict(At=[[.22, .11, .00], [.15, .26, .00], [.00, .00, .00]], c=[4, 3, 8], g=[.55, .45, .7],
               m=[.0015, .0013, .0024], amp=[.9, .8, .6], peak=[14, 15, 13], level=dict(form="jump", sd=.6, tau=1600),
               cm=dict(p=.35, law="fixed", nmax=3, mix=_mix(.6), delay="beta", a=3.0, b=2.0)),
}


def cm_count(rng, cm):
    if cm["law"] == "poisson":
        return 1 + int(rng.poisson(cm["nu"]))
    if cm["law"] == "geom":
        return int(rng.geometric(1.0 / cm["nmean"]))
    return int(rng.integers(1, cm["nmax"] + 1))


def cm_mean(cm):
    return {"poisson": 1 + cm.get("nu", 0), "geom": cm.get("nmean", 0), "fixed": (1 + cm.get("nmax", 0)) / 2}[cm["law"]]


def cm_delays(rng, cm, n):
    span = W_CM - CM_MIN
    if cm["delay"] == "exp":
        s = cm["scale"]; u = rng.uniform(0.0, 1.0, n)
        x = -s * np.log(1.0 - u * (1.0 - np.exp(-span / s)))
    elif cm["delay"] == "unif":
        x = rng.uniform(0.0, span, n)
    else:
        x = span * rng.beta(cm["a"], cm["b"], n)
    return CM_MIN + x


def simulate(spec, rng):
    At = np.asarray(spec["At"], float); cm = spec["cm"]
    times, typ, cause = [], [], []     # cause: 0 exo primary, 1 exo follower, 2 response primary, 3 response follower

    def add_burst(t0, i, base):
        if rng.uniform() < cm["p"]:
            nf = cm_count(rng, cm)
            regs = rng.choice(D, nf, p=cm["mix"][i])
            for r, dl in zip(regs, cm_delays(rng, cm, nf)):
                if t0 + dl < T_END:
                    times.append(t0 + dl); typ.append(int(r)); cause.append(base + 1)
    for i in range(D):
        ts, lv = level_path(rng, spec["level"])
        lam_max = lv.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        n = rng.poisson(lam_max * T_END)
        x = np.sort(rng.uniform(0.0, T_END, n))
        reg = np.searchsorted(ts, x, side="right") - 1
        lam = lv[reg] * spec["m"][i] * shape((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i])
        keep = rng.uniform(0.0, 1.0, n) < lam / lam_max
        for t0 in x[keep]:
            times.append(t0); typ.append(i); cause.append(0)
            add_burst(t0, i, 0)
    frontier = list(range(len(times)))
    while frontier:
        nxt = []
        for k in frontier:
            j, tk = typ[k], times[k]
            for i in range(D):
                nc = rng.poisson(At[i, j])
                if nc:
                    for dl in lomax_delays(rng, spec["c"][j], spec["g"][j], nc):
                        if tk + dl < T_END:
                            times.append(tk + dl); typ.append(i); cause.append(2); nxt.append(len(times) - 1)
                            n0 = len(times)
                            add_burst(tk + dl, i, 2)
                            nxt.extend(range(n0, len(times)))
        frontier = nxt
    # bursts of exogenous primaries were added before the frontier was built, so their followers are in it
    times = np.round(np.asarray(times), 3); typ = np.asarray(typ); cause = np.asarray(cause)
    o = np.lexsort((typ, times))
    return times[o], typ[o], cause[o]


def truth(spec):
    At = np.asarray(spec["At"]); cm = spec["cm"]
    M = cm["p"] * cm_mean(cm) * np.asarray(cm["mix"]).T      # M[i, k]: type-i followers per type-k primary
    A = (np.eye(D) + M) @ At
    return A, M


def main():
    out, name, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    spec = PROTO[name]
    rng = np.random.default_rng(seed)
    t, c, cause = simulate(spec, rng)
    d = Path(out) / name; d.mkdir(parents=True, exist_ok=True)
    with open(d / "calls.csv", "w", newline="\n") as fh:
        fh.write("time,species\n")
        for a, b in zip(t, c):
            fh.write(f"{a:.3f},{b}\n")
    with open(d / "record.csv", "w", newline="\n") as fh:
        fh.write(f"start,end\n0,{T_END:.0f}\n")
    A, M = truth(spec)
    f = [float(np.isin(cause[c == i], (2, 3)).mean()) for i in range(D)]
    tr = dict(A=A.round(6).tolist(), At=spec["At"], rho=float(max(abs(np.linalg.eigvals(A)))),
              rho_t=float(max(abs(np.linalg.eigvals(np.asarray(spec["At"]))))), f=f, n=int(len(t)),
              share=[float((cause == k).mean()) for k in range(4)])
    (d / "truth.json").write_text(json.dumps(tr))
    print(name, json.dumps(tr))


if __name__ == "__main__":
    main()

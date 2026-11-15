"""Kill-fast prototype generator for #392870 (news-spike reflexivity).

Exogenous decisions of instrument i: base Cox process m_i s_i(h) C(t) D_i(t) (common x instrument factor)
PLUS news-driven decisions: unrecorded news events at Poisson times (rate nu per s), each with a size E (mean 1);
event k evokes Poisson(E_k a_i) news-driven decisions on instrument i at delays from one profile phi (non-increasing
density on [0, NCUT]). Every decision may be a burst (legs inherit the cause), every trade evokes Poisson(B[i][j])
decisions at truncated-Lomax delays (#393492 structure).

cause codes: 0 base exogenous primary, 1 leg of base exo, 2 evoked primary, 3 leg of evoked, 4 news primary,
5 leg of news decision.
"""
import json
import sys
from pathlib import Path

import numpy as np

D = 3
DAY = 86400.0
T_END = 30 * DAY
CUT = 600.0
NCUT = 1800.0
LEG_LO, LEG_HI = 0.01, 2.0
WARM = 3 * 3600.0


def _rows(*r):
    return [list(x) for x in r]


def lomax_draw(rng, c, g, n):
    zt = 1.0 - (1.0 + CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * zt) ** (-1.0 / g) - 1.0)


def daily(hour, a, h0):
    return 1.0 + a * np.cos(2.0 * np.pi * (hour - h0) / 24.0)


def factor_path(rng, fx, horizon):
    sd, tau = fx["sd"], fx["tau"]
    if fx["form"] == "logou":
        dt = 10.0
        n = int((horizon + WARM) / dt) + 1
        rho = np.exp(-dt / tau)
        z = np.empty(n)
        z[0] = sd * rng.normal()
        eps = rng.normal(0.0, sd * np.sqrt(1.0 - rho * rho), n)
        for k in range(1, n):
            z[k] = rho * z[k - 1] + eps[k]
        skip = int(WARM / dt)
        return np.arange(n - skip) * dt, np.exp(z[skip:] - 0.5 * sd * sd)
    edges = [-WARM]
    while edges[-1] < horizon:
        edges.append(edges[-1] + (rng.exponential(tau) if fx["form"] == "jump" else rng.gamma(3.0, tau / 3.0)))
    edges = np.asarray(edges[:-1])
    vals = np.exp(sd * rng.normal(0.0, 1.0, len(edges)) - 0.5 * sd * sd)
    k0 = np.searchsorted(edges, 0.0, side="right") - 1
    edges, vals = edges[k0:].copy(), vals[k0:]
    edges[0] = 0.0
    return edges, vals


def lookup(path, x):
    edges, vals = path
    return vals[np.searchsorted(edges, x, side="right") - 1]


def size_draw(rng, bl):
    if bl["law"] == "poisson":
        return 1 + int(rng.poisson(bl["nu"]))
    if bl["law"] == "geom":
        return int(rng.geometric(1.0 / bl["nm"]))
    return int(rng.integers(1, bl["nx"] + 1))


def size_moments(bl):
    if bl["law"] == "poisson":
        m1, v = 1.0 + bl["nu"], bl["nu"]
    elif bl["law"] == "geom":
        m1 = bl["nm"]; v = m1 * (m1 - 1.0)
    else:
        k = bl["nx"]; m1 = (1.0 + k) / 2.0; v = (k * k - 1.0) / 12.0
    p = bl["p"]
    return p * m1, p * (v + m1 * m1) - (p * m1) ** 2


def delay_draw(rng, bl, n):
    span = LEG_HI - LEG_LO
    if bl["delay"] == "exp":
        s = bl["scale"]
        x = -s * np.log(1.0 - rng.uniform(0.0, 1.0, n) * (1.0 - np.exp(-span / s)))
    elif bl["delay"] == "unif":
        x = rng.uniform(0.0, span, n)
    else:
        x = span * rng.beta(bl["ba"], bl["bb"], n)
    return LEG_LO + x


def news_size(rng, nw, n):
    if nw["size"] == "lognormal":
        s = nw["sd"]
        return np.exp(s * rng.normal(0.0, 1.0, n) - 0.5 * s * s)
    if nw["size"] == "gamma":
        k = nw["shape"]
        return rng.gamma(k, 1.0 / k, n)
    return rng.exponential(1.0, n)


def news_delay(rng, nw, n):
    """Delays from the news profile phi on [0, NCUT] (non-increasing density)."""
    th = nw["theta"]
    if nw["profile"] == "exp":
        zt = 1.0 - np.exp(-NCUT / th)
        return -th * np.log(1.0 - rng.uniform(0.0, 1.0, n) * zt)
    if nw["profile"] == "pareto":
        b = nw["beta"]                       # density prop. to (1 + t/th)^-b
        zt = 1.0 - (1.0 + NCUT / th) ** (1.0 - b)
        return th * ((1.0 - rng.uniform(0.0, 1.0, n) * zt) ** (1.0 / (1.0 - b)) - 1.0)
    # plateau: uniform on [0, w] with prob pw, else exponential theta (truncated) -- non-increasing
    w, pw = nw["w"], nw["pw"]
    out = np.empty(n)
    fl = rng.uniform(size=n) < pw
    out[fl] = rng.uniform(0.0, w, fl.sum())
    zt = 1.0 - np.exp(-NCUT / th)
    out[~fl] = -th * np.log(1.0 - rng.uniform(0.0, 1.0, (~fl).sum()) * zt)
    return out


def news_profile(nw, x):
    th = nw["theta"]
    x = np.asarray(x, float)
    if nw["profile"] == "exp":
        v = np.exp(-x / th) / (th * (1.0 - np.exp(-NCUT / th)))
    elif nw["profile"] == "pareto":
        b = nw["beta"]
        zt = 1.0 - (1.0 + NCUT / th) ** (1.0 - b)
        v = (b - 1.0) / th * (1.0 + x / th) ** (-b) / zt
    else:
        w, pw = nw["w"], nw["pw"]
        zt = 1.0 - np.exp(-NCUT / th)
        v = pw * (x <= w) / w + (1.0 - pw) * np.exp(-x / th) / (th * zt)
    return np.where((x >= 0) & (x <= NCUT), v, 0.0)


def simulate(spec, rng):
    B = np.asarray(spec["B"], float)
    bl = spec["burst"]; nw = spec["news"]
    tt, ii, cc, pp = [], [], [], []

    def execute(t0, i, code, parent=-1):
        new = []
        if t0 < T_END:
            tt.append(t0); ii.append(i); cc.append(code); pp.append(parent); new.append(len(tt) - 1)
        prim = len(tt) - 1
        if rng.uniform() < bl["p"]:
            n = size_draw(rng, bl)
            for k, d in zip(rng.choice(D, n, p=bl["mix"][i]), delay_draw(rng, bl, n)):
                if t0 + d < T_END:
                    tt.append(t0 + d); ii.append(int(k)); cc.append(code + 1); pp.append(prim); new.append(len(tt) - 1)
        return new

    common = factor_path(rng, spec["C"], T_END)
    wave = []
    for i in range(D):
        own = factor_path(rng, spec["Dq"], T_END)
        top = common[1].max() * own[1].max() * spec["m"][i] * (1.0 + spec["a"][i]) * 1.0001
        x = np.sort(rng.uniform(0.0, T_END, rng.poisson(top * T_END)))
        lam = (lookup(common, x) * lookup(own, x) * spec["m"][i]
               * daily((x % DAY) / 3600.0, spec["a"][i], spec["h"][i]))
        for t0 in x[rng.uniform(0.0, 1.0, len(x)) < lam / top]:
            wave.extend(execute(t0, i, 0))
    # news events
    ne = rng.poisson(nw["rate"] * T_END)
    tau = np.sort(rng.uniform(0.0, T_END, ne))
    size = news_size(rng, nw, ne)
    for ke, (tk, ek) in enumerate(zip(tau, size)):
        for i in range(D):
            nc = rng.poisson(ek * nw["load"][i])
            for d in news_delay(rng, nw, nc):
                if tk + d < T_END:
                    wave.extend(execute(tk + d, i, 4, ke))
    while wave:
        nxt = []
        for k in wave:
            j, tk = ii[k], tt[k]
            for i in range(D):
                nc = rng.poisson(B[i, j])
                if nc == 0:
                    continue
                for d in lomax_draw(rng, spec["c"][j], spec["g"][j], nc):
                    if tk + d < T_END:
                        nxt.extend(execute(tk + d, i, 2, k))
        wave = nxt
    t = np.round(np.asarray(tt), 3); ins = np.asarray(ii, np.int64); cause = np.asarray(cc, np.int64)
    o = np.lexsort((ins, t))
    inv = np.empty_like(o); inv[o] = np.arange(len(o))
    par = np.asarray(pp, np.int64)
    role = np.where(cause % 2 == 1, 1, np.where(cause == 0, 0, np.where(cause == 2, 2, 3)))
    parent = np.where((role == 1) | (role == 2), inv[np.maximum(par, 0)], par)
    simulate.labels = dict(role=role[o], parent=parent[o], tau=tau, size=size)
    return t[o], ins[o], cause[o], tau, size


def trade_matrix(spec):
    bl = spec["burst"]
    m1 = size_moments(bl)[0]
    M = m1 * np.asarray(bl["mix"], float).T
    return (np.eye(D) + M) @ np.asarray(spec["B"], float)


def truth_record(spec, t, ins, cause, tau):
    A = trade_matrix(spec)
    return {
        "branching_matrix": A.round(12).tolist(),
        "spectral_radius": round(float(np.max(np.abs(np.linalg.eigvals(A)))), 12),
        "endogenous_fraction": [float(np.isin(cause[ins == i], (2, 3)).mean()) for i in range(D)],
        "news_fraction": [float(np.isin(cause[ins == i], (4, 5)).mean()) for i in range(D)],
        "leg_share": [float(np.isin(cause[ins == i], (1, 3, 5)).mean()) for i in range(D)],
        "n_trades": int(len(t)), "n_by_instrument": np.bincount(ins, minlength=D).tolist(),
        "n_news_events": int(len(tau)), "seed": spec["seed"],
    }


def write_dataset(folder, t, ins, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        fh.write(f"{0.0:.3f},{T_END:.3f}\n")
    with open(folder / f"{prefix}trades.csv", "w", newline="\n") as fh:
        fh.write("time,instrument\n")
        fh.writelines(f"{a:.3f},{b}\n" for a, b in zip(t, ins))


MIX = _rows((.80, .10, .10), (.10, .80, .10), (.10, .10, .80))
SPECS = {
    "p1": dict(seed=11, B=[[.28, .08, .03], [.06, .26, .05], [.04, .09, .28]], c=[4, 8, 5], g=[.5, .7, .6],
               m=[.0008, .0008, .0008], a=[.36, .24, .42], h=[15, 16, 14],
               C=dict(form="jump", sd=0.6, tau=2400), Dq=dict(form="logou", sd=0.3, tau=1900),
               burst=dict(p=.25, law="geom", nm=3.0, delay="unif", mix=MIX),
               news=dict(rate=6 / DAY, size="lognormal", sd=0.8, load=[3.0, 3.0, 3.0], profile="exp", theta=60.0)),
    "p2": dict(seed=12, B=[[.24, .10, .00], [.10, .30, .06], [.06, .00, .22]], c=[3, 6, 12], g=[.45, .6, .8],
               m=[.0008, .0009, .0009], a=[.30, .42, .24], h=[16, 15, 17],
               C=dict(form="logou", sd=0.6, tau=3000), Dq=dict(form="semimarkov", sd=0.3, tau=2000),
               burst=dict(p=.30, law="poisson", nu=1.5, delay="beta", ba=2.0, bb=3.0, mix=MIX),
               news=dict(rate=12 / DAY, size="gamma", shape=2.0, load=[1.5, 2.0, 1.5], profile="pareto",
                         theta=60.0, beta=2.5)),
    "p3": dict(seed=13, B=[[.18, .16, .00], [.05, .12, .06], [.12, .08, .22]], c=[5, 3.5, 11], g=[.6, .45, .75],
               m=[.0008, .0009, .0008], a=[.48, .48, .36], h=[14, 15, 16],
               C=dict(form="semimarkov", sd=0.6, tau=2000), Dq=dict(form="jump", sd=0.3, tau=1800),
               burst=dict(p=.35, law="unif", nx=5, delay="exp", scale=.6, mix=MIX),
               news=dict(rate=4 / DAY, size="exp", load=[5.0, 4.0, 6.0], profile="exp", theta=120.0)),
    "p4": dict(seed=14, B=[[.32, .05, .08], [.08, .28, .00], [.05, .12, .24]], c=[3, 6, 4], g=[.5, .7, .6],
               m=[.0008, .0008, .0009], a=[.42, .30, .48], h=[15, 14, 16],
               C=dict(form="jump", sd=0.6, tau=2700), Dq=dict(form="jump", sd=0.3, tau=1800),
               burst=dict(p=.28, law="poisson", nu=1.8, delay="exp", scale=.5, mix=MIX),
               news=dict(rate=8 / DAY, size="lognormal", sd=0.6, load=[2.5, 2.0, 3.0], profile="plateau",
                         theta=90.0, w=40.0, pw=0.3)),
}


for _s in SPECS.values():
    _s["B"] = (np.asarray(_s["B"]) * 0.6).tolist()
    _s["news"]["load"] = [x * 2.5 for x in _s["news"]["load"]]
    _s["m"] = [x * 1.1 for x in _s["m"]]


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    names = sys.argv[2:] or list(SPECS)
    for nm in names:
        spec = SPECS[nm]
        t, ins, cause, tau, size = simulate(spec, np.random.default_rng(spec["seed"]))
        write_dataset(out / nm, t, ins)
        rec = truth_record(spec, t, ins, cause, tau)
        np.savez(out / nm / "labels.npz", **simulate.labels)
        with open(out / nm / "truth.json", "w") as fh:
            json.dump(rec, fh, indent=1)
        print(nm, rec["n_trades"], rec["n_news_events"], "rho", round(rec["spectral_radius"], 3),
              "f", np.round(rec["endogenous_fraction"], 3), "news", np.round(rec["news_fraction"], 3),
              "legs", np.round(rec["leg_share"], 3))

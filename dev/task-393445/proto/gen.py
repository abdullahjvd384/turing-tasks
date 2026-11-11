"""Prototype generator for #393445 (kill-fast bench): trade records with execution bursts that inherit the
decision's cause AND latency-bound fast reactions (hedges) whose delays fall inside the burst window.

Per dataset: three instruments, a continuous record of N_DAYS days, trade times in seconds, millisecond resolution.

  decisions   exogenous primaries: Cox process L_i(t) m_i s_i(hour), s_i a two-harmonic daily shape (mean 1),
              L_i a hidden mean-1 activity level (jump / logou / semimarkov), independent between instruments,
              one law for the three instruments.
  evocation   every trade of instrument j evokes Poisson(Bs[i][j]) SLOW decisions on i at truncated-Lomax delays
              (c_j, gamma_j, support 600 s) and Poisson(Bf[i][j]) FAST decisions on i at delays from one fast law
              phi on [F_LO, F_HI] s (form per dataset). Both kinds are ordinary evoked decisions.
  bursts      every decision (exogenous, slow or fast) is a burst with probability p: n >= 1 later trades at delays
              in [0.01, 2] s after its primary, instruments from row mix[i] (i = primary instrument), one delay law;
              later trades never lead bursts; every trade of a decision has the decision's cause and parent.

Truth: B = Bs + Bf, M[i][k] = p E[n] mix[k][i], A = (I + M) B, rho(A), realised endogenous fraction, and the fast
share of evoked decisions per parent instrument s_j = sum_i Bf[i][j] / sum_i B[i][j].

usage: python gen.py OUT_DIR NAME [--offset K]
"""
import json
import sys
from pathlib import Path

import numpy as np

D = 3
N_DAYS = 28
DAY = 86400.0
T_END = N_DAYS * DAY
L_CUT = 600.0
W_LO, W_HI = 0.01, 2.0
F_LO, F_HI = 0.02, 0.5
BURN = 3 * 3600.0


def mixm(rows):
    m = np.asarray(rows, float)
    return (m / m.sum(1, keepdims=True)).tolist()


BENCH = {
    "b1": dict(seed=11, Bs=[[.20, .04, .00], [.05, .16, .03], [.00, .08, .18]],
               Bf=[[.03, .08, .05], [.07, .02, .06], [.04, .07, .03]], c=[4, 8, 5], g=[.5, .7, .6],
               fast=dict(form="lognorm", med=.09, sdl=.5), m=[.0011, .0010, .0011],
               day=dict(a1=[.5, .4, .6], p1=[15, 16, 14], a2=[.15, .1, .2], p2=[3, 5, 4]),
               level=dict(form="jump", sd=.6, tau=1800),
               burst=dict(p=.25, law="poisson", nu=2.0, mix=mixm([[8, 1.5, .5], [1, 7, 2], [.5, 1.5, 8]]),
                          delay="exp", scale=.6)),
    "b2": dict(seed=12, Bs=[[.20, .03, .03], [.03, .17, .05], [.05, .03, .17]],
               Bf=[[.02, .10, .06], [.09, .02, .04], [.05, .05, .02]], c=[3, 7, 12], g=[.45, .6, .8],
               fast=dict(form="unif"), m=[.0009, .0009, .0008],
               day=dict(a1=[.4, .6, .3], p1=[16, 15, 17], a2=[.2, .1, .15], p2=[9, 2, 6]),
               level=dict(form="logou", sd=.6, tau=2400),
               burst=dict(p=.22, law="geom", nmean=3.0, mix=mixm([[7, 2, 1], [2, 7, 1], [1, 1, 8]]), delay="unif")),
    "b3": dict(seed=13, Bs=[[.10, .08, .00], [.03, .05, .03], [.06, .04, .12]],
               Bf=[[.03, .09, .02], [.08, .02, .06], [.02, .07, .03]], c=[5, 3.5, 10], g=[.6, .45, .75],
               fast=dict(form="gamma", k=3.0, mean=.18), m=[.0010, .0011, .0010],
               day=dict(a1=[.7, .7, .5], p1=[14, 15, 16], a2=[.1, .2, .1], p2=[2, 8, 4]),
               level=dict(form="semimarkov", sd=.65, tau=2000),
               burst=dict(p=.30, law="fixed", nmax=6, mix=mixm([[6, 3, 1], [1, 8, 1], [2, 2, 6]]), delay="beta",
                          a=2.0, b=3.0)),
    "b4": dict(seed=14, Bs=[[.08, .00, .03], [.03, .09, .00], [.00, .03, .12]],
               Bf=[[.03, .09, .07], [.08, .03, .06], [.06, .08, .03]], c=[6, 3, 8], g=[.6, .5, .7],
               fast=dict(form="lognorm", med=.15, sdl=.6), m=[.0016, .0015, .0017],
               day=dict(a1=[.5, .5, .5], p1=[15, 13, 17], a2=[.2, .2, .2], p2=[6, 6, 6]),
               level=dict(form="jump", sd=.55, tau=1500),
               burst=dict(p=.33, law="poisson", nu=1.5, mix=mixm([[9, .5, .5], [1, 8, 1], [1.5, .5, 8]]),
                          delay="exp", scale=.8)),
}


def day_shape(hour, d, i):
    w = 2.0 * np.pi / 24.0
    return 1.0 + d["a1"][i] * np.cos(w * (hour - d["p1"][i])) + d["a2"][i] * np.cos(2 * w * (hour - d["p2"][i]))


def lomax(rng, c, g, n):
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def fast_delays(rng, fl, n):
    """n draws from the fast-reaction law on [F_LO, F_HI] (rejection from the untruncated form)."""
    out = np.empty(0)
    while out.size < n:
        k = 2 * (n - out.size) + 8
        if fl["form"] == "unif":
            x = rng.uniform(F_LO, F_HI, k)
        elif fl["form"] == "lognorm":
            x = fl["med"] * np.exp(fl["sdl"] * rng.normal(size=k))
        else:
            x = rng.gamma(fl["k"], fl["mean"] / fl["k"], k)
        out = np.r_[out, x[(x >= F_LO) & (x <= F_HI)]]
    return out[:n]


def level_path(rng, lev):
    sd, tau, form = lev["sd"], lev["tau"], lev["form"]
    if form == "logou":
        dt = 10.0
        n = int((T_END + BURN) / dt)
        a = np.exp(-dt / tau)
        e = rng.normal(0.0, sd * np.sqrt(1.0 - a * a), n)
        x = np.empty(n); x[0] = sd * rng.normal()
        for k in range(1, n):
            x[k] = a * x[k - 1] + e[k]
        skip = int(BURN / dt)
        return np.arange(n - skip) * dt, np.exp(x[skip:] - 0.5 * sd * sd)
    ts = [-BURN]
    while ts[-1] < T_END:
        ts.append(ts[-1] + (rng.exponential(tau) if form == "jump" else rng.gamma(3.0, tau / 3.0)))
    ts = np.asarray(ts[:-1])
    lv = np.exp(sd * rng.normal(size=len(ts)) - 0.5 * sd * sd)
    first = np.searchsorted(ts, 0.0, side="right") - 1
    ts, lv = ts[first:].copy(), lv[first:]
    ts[0] = 0.0
    return ts, lv


def n_later(rng, bl):
    if bl["law"] == "poisson":
        return 1 + int(rng.poisson(bl["nu"]))
    if bl["law"] == "geom":
        return int(rng.geometric(1.0 / bl["nmean"]))
    return int(rng.integers(1, bl["nmax"] + 1))


def mean_later(bl):
    return {"poisson": lambda: 1.0 + bl["nu"], "geom": lambda: bl["nmean"],
            "fixed": lambda: (1.0 + bl["nmax"]) / 2.0}[bl["law"]]()


def leg_delays(rng, bl, n):
    span = W_HI - W_LO
    if bl["delay"] == "exp":
        s = bl["scale"]
        x = -s * np.log(1.0 - rng.uniform(size=n) * (1.0 - np.exp(-span / s)))
    elif bl["delay"] == "unif":
        x = rng.uniform(0.0, span, n)
    else:
        x = span * rng.beta(bl["a"], bl["b"], n)
    return W_LO + x


def simulate(spec, rng):
    """kind: 0 exogenous primary, 1 later trade of an exogenous decision, 2 slow-evoked primary,
    3 later trade of a slow-evoked decision, 4 fast-evoked primary, 5 later trade of a fast-evoked decision."""
    Bs, Bf, bl = np.asarray(spec["Bs"]), np.asarray(spec["Bf"]), spec["burst"]
    T, I, K = [], [], []

    def decision(t0, i, kind):
        T.append(t0); I.append(i); K.append(kind)
        idx = [len(T) - 1]
        if rng.uniform() < bl["p"]:
            n = n_later(rng, bl)
            for r, dl in zip(rng.choice(D, n, p=bl["mix"][i]), leg_delays(rng, bl, n)):
                if t0 + dl < T_END:
                    T.append(t0 + dl); I.append(int(r)); K.append(kind + 1); idx.append(len(T) - 1)
        return idx

    frontier = []
    for i in range(D):
        ts, lv = level_path(rng, spec["level"])
        d = spec["day"]
        lam_max = lv.max() * spec["m"][i] * (1.0 + d["a1"][i] + d["a2"][i]) * 1.0001
        x = np.sort(rng.uniform(0.0, T_END, rng.poisson(lam_max * T_END)))
        lam = lv[np.searchsorted(ts, x, side="right") - 1] * spec["m"][i] * day_shape((x % DAY) / 3600.0, d, i)
        for t0 in x[rng.uniform(size=x.size) < lam / lam_max]:
            frontier += decision(t0, i, 0)
    while frontier:
        nxt = []
        for k in frontier:
            j, tk = I[k], T[k]
            for i in range(D):
                ns, nf = rng.poisson(Bs[i, j]), rng.poisson(Bf[i, j])
                for dl in (lomax(rng, spec["c"][j], spec["g"][j], ns) if ns else ()):
                    if tk + dl < T_END:
                        nxt += decision(tk + dl, i, 2)
                for dl in (fast_delays(rng, spec["fast"], nf) if nf else ()):
                    if tk + dl < T_END:
                        nxt += decision(tk + dl, i, 4)
        frontier = nxt
    T = np.round(np.asarray(T), 3); I = np.asarray(I); K = np.asarray(K)
    o = np.lexsort((I, T))
    return T[o], I[o], K[o]


def truth(spec, I, K):
    bl = spec["burst"]
    Bs, Bf = np.asarray(spec["Bs"]), np.asarray(spec["Bf"])
    B = Bs + Bf
    M = bl["p"] * mean_later(bl) * np.asarray(bl["mix"]).T
    A = (np.eye(D) + M) @ B
    return dict(branching_matrix=A.round(12).tolist(), spectral_radius=round(float(max(abs(np.linalg.eigvals(A)))), 12),
                endogenous_fraction=[float(np.isin(K[I == i], (2, 3, 4, 5)).mean()) for i in range(D)],
                fast_share=(Bf.sum(0) / B.sum(0)).round(12).tolist(),
                decision_matrix=B.round(12).tolist(), Bs=spec["Bs"], Bf=spec["Bf"],
                burst_share=[float(np.isin(K[I == i], (1, 3, 5)).mean()) for i in range(D)],
                fast_primary_share=float(np.isin(K, (4,)).mean()), n_trades=int(len(I)),
                n_by_instrument=np.bincount(I, minlength=D).tolist())


def write(folder, T, I):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "record.csv", "w", newline="\n") as fh:
        fh.write(f"start,end\n0.000,{T_END:.3f}\n")
    with open(folder / "trades.csv", "w", newline="\n") as fh:
        fh.write("time,instrument\n")
        fh.writelines(f"{t:.3f},{r}\n" for t, r in zip(T, I))


if __name__ == "__main__":
    args = sys.argv[1:]
    off = 0
    if "--offset" in args:
        k = args.index("--offset"); off = int(args[k + 1]); del args[k:k + 2]
    out, name = Path(args[0]), args[1]
    spec = BENCH[name]
    T, I, K = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * off))
    write(out, T, I)
    tr = truth(spec, I, K)
    (out / "truth.json").write_text(json.dumps(tr, indent=1), encoding="utf-8")
    print(name, tr["n_trades"], "rho=%.3f" % tr["spectral_radius"], "f=", np.round(tr["endogenous_fraction"], 3),
          "fast=", np.round(tr["fast_share"], 3), "burst=", np.round(tr["burst_share"], 3))

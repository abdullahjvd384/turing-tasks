"""Kill-fast prototype generator for #392708 (impact-weighted trade reflexivity).

Decisions as in #393492 (primary trade, optional burst of later trades within [0.01, 2] s that inherit the
decision's cause, exogenous primaries from a Cox process with a hidden level), plus:
  * every trade carries a recorded notional value v (thousands of USDT), iid per instrument, independent of role;
  * a trade's reactivity is its marginal impact within its decision: with Q_prev the cumulative value of the
    earlier trades of the same decision, w = (Q_prev + v)^alpha - Q_prev^alpha (concave impact law, telescoping
    to Q^alpha for the whole decision);
  * a trade of instrument j evokes Poisson(B[i, j] * w) decisions on instrument i at truncated Lomax delays
    (c_j, gamma_j) measured from that trade.
Truth: B, alpha (parameters), realised endogenous fraction per instrument.

usage: python gen.py OUT_DIR NAME [SEED]
"""
import json
import sys
from pathlib import Path

import numpy as np

D = 3
DAY = 86400.0
T_END = 30 * DAY
L_CUT = 600.0
W = 2.0
BMIN = 0.01
BURN = 3 * 3600.0


def mixm(d):
    o = (1.0 - d) / 2.0
    return [[d, o, o], [o, d, o], [o, o, d]]


BENCH = {
    "b1": dict(B=[[.30, .08, .00], [.06, .25, .05], [.00, .10, .28]], alpha=.5, c=[4, 9, 6], g=[.5, .7, .6],
               m=[.0010, .0009, .0010], amp=[.6, .4, .7], peak=[15, 16, 14], level=("jump", .6, 1800),
               vmed=[.8, .5, 1.2], vsd=.9, burst=dict(p=.45, law="poisson", nu=2.0, d=.75, delay="exp", scale=.6)),
    "b2": dict(B=[[.35, .05, .05], [.05, .30, .08], [.08, .05, .30]], alpha=.3, c=[3, 7, 14], g=[.4, .6, .8],
               m=[.0008, .0009, .0008], amp=[.5, .7, .4], peak=[16, 15, 17], level=("logou", .55, 2400),
               vmed=[.6, .6, .9], vsd=.8, burst=dict(p=.55, law="geom", nmean=3.0, d=.7, delay="unif")),
    "b3": dict(B=[[.16, .12, .00], [.04, .09, .04], [.09, .06, .18]], alpha=.75, c=[5, 3.5, 11], g=[.6, .45, .75],
               m=[.0012, .0012, .0011], amp=[.9, .9, .7], peak=[14, 15, 16], level=("semimarkov", .65, 2000),
               vmed=[.4, 1.0, .7], vsd=1.0, burst=dict(p=.6, law="fixed", nmax=6, d=.6, delay="beta", a=2., b=3.)),
}


def lomax(rng, c, g, n):
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0, 1, n) * z) ** (-1.0 / g) - 1.0)


def level_path(rng, form, sd, tau):
    if form == "logou":
        dt = 10.0
        n = int((T_END + BURN) / dt)
        a = np.exp(-dt / tau)
        e = rng.normal(0.0, sd * np.sqrt(1 - a * a), n)
        x = np.empty(n); x[0] = sd * rng.normal()
        for k in range(1, n):
            x[k] = a * x[k - 1] + e[k]
        sk = int(BURN / dt)
        return np.arange(n - sk) * dt, np.exp(x[sk:] - .5 * sd * sd)
    ts = [-BURN]
    while ts[-1] < T_END:
        ts.append(ts[-1] + (rng.exponential(tau) if form == "jump" else rng.gamma(3.0, tau / 3.0)))
    ts = np.asarray(ts[:-1]); lv = np.exp(sd * rng.normal(0, 1, len(ts)) - .5 * sd * sd)
    f = np.searchsorted(ts, 0.0, side="right") - 1
    ts = ts[f:].copy(); lv = lv[f:]; ts[0] = 0.0
    return ts, lv


def n_later(rng, bl):
    if rng.uniform() >= bl["p"]:
        return 0
    if bl["law"] == "poisson":
        return 1 + int(rng.poisson(bl["nu"]))
    if bl["law"] == "geom":
        return int(rng.geometric(1.0 / bl["nmean"]))
    return int(rng.integers(1, bl["nmax"] + 1))


def later_delays(rng, bl, n):
    span = W - BMIN
    if bl["delay"] == "exp":
        s = bl["scale"]; u = rng.uniform(0, 1, n)
        x = -s * np.log(1 - u * (1 - np.exp(-span / s)))
    elif bl["delay"] == "unif":
        x = rng.uniform(0, span, n)
    else:
        x = span * rng.beta(bl["a"], bl["b"], n)
    return BMIN + x


def simulate(sp, rng):
    B = np.asarray(sp["B"], float); al = sp["alpha"]; bl = sp["burst"]; mix = np.asarray(mixm(bl["d"]))
    vmed = np.asarray(sp["vmed"]); vsd = sp["vsd"]
    T, I, V, C, WT = [], [], [], [], []      # time, instrument, value, cause (0 exo, 1 endo), weight

    def decision(t0, i, cause):
        nl = n_later(rng, bl)
        tt = np.r_[t0, t0 + np.sort(later_delays(rng, bl, nl))] if nl else np.array([t0])
        ii = np.r_[i, rng.choice(D, nl, p=mix[i])] if nl else np.array([i])
        vv = np.round(vmed[ii] * np.exp(vsd * rng.normal(0, 1, len(ii))), 4)
        vv = np.maximum(vv, 1e-4)
        cum = np.r_[0.0, np.cumsum(vv)]
        w = cum[1:] ** al - cum[:-1] ** al
        idx = []
        for k in range(len(tt)):
            if tt[k] < T_END:
                T.append(tt[k]); I.append(int(ii[k])); V.append(vv[k]); C.append(cause); WT.append(w[k])
                idx.append(len(T) - 1)
        return idx

    front = []
    for i in range(D):
        ts, lv = level_path(rng, *sp["level"])
        lmax = lv.max() * sp["m"][i] * (1 + sp["amp"][i]) * 1.0001
        x = np.sort(rng.uniform(0, T_END, rng.poisson(lmax * T_END)))
        lam = lv[np.searchsorted(ts, x, side="right") - 1] * sp["m"][i] * (
            1 + sp["amp"][i] * np.cos(2 * np.pi * ((x % DAY) / 3600.0 - sp["peak"][i]) / 24.0))
        for t0 in x[rng.uniform(0, 1, len(x)) < lam / lmax]:
            front += decision(t0, i, 0)
    while front:
        nxt = []
        for k in front:
            j, tk, wk = I[k], T[k], WT[k]
            for i in range(D):
                nc = rng.poisson(B[i, j] * wk)
                for dl in (lomax(rng, sp["c"][j], sp["g"][j], nc) if nc else []):
                    if tk + dl < T_END:
                        nxt += decision(tk + dl, i, 1)
        front = nxt
    T = np.round(np.asarray(T), 3); I = np.asarray(I); V = np.asarray(V); C = np.asarray(C)
    o = np.lexsort((I, T))
    return T[o], I[o], V[o], C[o]


def growth(sp, n=200000, seed=0):
    """Next-generation matrix over decisions by primary instrument (Monte Carlo of the decision law):
    G[i, j] = expected decisions on i evoked by one decision on j; also E[trades per decision]."""
    rng = np.random.default_rng(seed)
    B = np.asarray(sp["B"], float); al = sp["alpha"]; bl = sp["burst"]; mix = np.asarray(mixm(bl["d"]))
    G = np.zeros((D, D)); ntr = np.zeros(D)
    for j in range(D):
        acc = np.zeros(D); nt = 0
        for _ in range(n // 10):
            nl = n_later(rng, bl)
            ii = np.r_[j, rng.choice(D, nl, p=mix[j])] if nl else np.array([j])
            vv = sp["vmed"][0] * 0 + np.asarray(sp["vmed"])[ii] * np.exp(sp["vsd"] * rng.normal(0, 1, len(ii)))
            cum = np.r_[0.0, np.cumsum(vv)]; w = cum[1:] ** al - cum[:-1] ** al
            for k in range(len(ii)):
                acc += B[:, ii[k]] * w[k]
            nt += len(ii)
        G[:, j] = acc / (n // 10); ntr[j] = nt / (n // 10)
    return G, ntr


def main(out, name, seed):
    sp = BENCH[name]
    t, i, v, c = simulate(sp, np.random.default_rng(seed))
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "trades.csv", "w", newline="\n") as fh:
        fh.write("time,instrument,value\n")
        for a, b, x in zip(t, i, v):
            fh.write(f"{a:.3f},{b},{x:.4f}\n")
    with open(out / "record.csv", "w", newline="\n") as fh:
        fh.write(f"start,end\n0.000,{T_END:.3f}\n")
    tr = dict(B=sp["B"], alpha=sp["alpha"], f=[float(c[i == k].mean()) for k in range(D)], n=int(len(t)),
              n_by=np.bincount(i, minlength=D).tolist(), seed=seed)
    (out / "truth.json").write_text(json.dumps(tr, indent=1))
    print(name, seed, tr["n"], np.round(tr["f"], 3))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 11)

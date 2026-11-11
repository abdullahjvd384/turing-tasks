"""Synthetic trade records for hedge-burst-reflexivity (#393445).

One dataset = the trades of three instruments (labels 0, 1, 2) on one venue that trades around the clock, a
continuous record of N_DAYS days, times in seconds from 00:00 of the first day, rounded to the millisecond.

Every trade belongs to one trading decision; the first trade of a decision is its primary trade.

  * Exogenous decisions on instrument i: a Cox process with intensity L_i(t) m_i s_i(hour of day), where
        s_i(h) = 1 + a1_i cos(2 pi (h - p1_i) / 24) + a2_i cos(4 pi (h - p2_i) / 24)
    is a daily shape of mean 1 and L_i a hidden mean-1 activity level, one law for the three instruments,
    the three paths mutually independent and independent of the trades. Level forms (per dataset):
        jump        a fresh log-normal value at the epochs of a Poisson process of mean spacing tau
        logou       exp of a stationary Ornstein-Uhlenbeck process (correlation time tau), exact on a 10-s grid
        semimarkov  gamma(shape 3) regimes of mean tau, a fresh log-normal value per regime
    L_i(t) is log-normal with the same law at every t (simulated from BURN seconds before the record).
  * Evoked decisions. Every trade of instrument j, whatever its role, evokes two independent groups of decisions:
        power-law ("slow" in the code): Poisson(Bs[i][j]) decisions on instrument i, primary trades at
              delays from the truncated, shifted Lomax law g_j(s) ~ (1 + (s - D0) / c_j)^-(1 + gamma_j) on
              [D0, 600] s, D0 = 0.02 s (no reaction is faster than the 20-ms latency floor);
        fast (latency-bound hedges and quote matching): Poisson(Bf[i][j]) decisions on instrument i, primary
              trades at delays from ONE fast law phi on [F_LO, F_HI] = [0.02, 0.5] s (the same law for every
              pair (i, j); its form differs between datasets: lognorm, unif, gamma, twopeak = mixture of two
              log-normals), independent of the power-law group.
  * Bursts. Every decision (exogenous, slow or fast) is, independently, a burst with probability p: its primary
    trade is followed by n >= 1 later trades ("legs") at delays in [W_LO, W_HI] = [0.01, 2] s after the primary
    trade (true times); n from one law (poisson: 1 + Poisson(nu); geom: geometric with mean nmean; fixed: uniform
    on 1..nmax), given n the legs' instruments i.i.d. from row mix[i] (i = primary instrument) and their delays
    i.i.d. from one delay law (exp truncated, unif, beta), instruments independent of delays. Legs never have
    legs of their own; every leg evokes like any trade.
  * Cause: every trade has its decision's cause and parent; trades of evoked decisions are endogenous.
Trades at or after the end of the record are not recorded; no trade exists before time 0.

Truth (from the generating parameters, nothing fitted):
    B = Bs + Bf (decisions evoked per trade), M[i][k] = p E[n] mix[k][i] (legs on i per decision on k),
    A = (I + M) B (trade-level branching matrix), rho(A), the realised endogenous share of each instrument's
    recorded trades, and the fast share of the decisions evoked by one instrument-j trade,
    fast_share[j] = sum_i Bf[i][j] / sum_i B[i][j].
All randomness comes from per-dataset seeds; with numpy 1.26.4 every file is reproduced byte for byte.

usage:
  python generate_data.py OUT_DIR                     write OUT_DIR/environment/data/dataset_{1,2,3},
                                                      OUT_DIR/tests/data/hidden_{1..6}, ground_truth.json
                                                      and OUT_DIR/dev_truth.json
  python generate_data.py OUT_DIR --only NAME [--seed-offset K]
                                                      one specification, seed + 1000 K, as a folder with
                                                      trades.csv, record.csv, truth.json
  python generate_data.py --facts                     print the per-specification facts (no simulation)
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
D0 = 0.02          # latency floor of every reaction (s)
W_LO, W_HI = 0.01, 2.0
F_LO, F_HI = 0.02, 0.5
BURN = 3 * 3600.0


def _rows(m):
    m = np.asarray(m, float)
    return (m / m.sum(1, keepdims=True)).round(6).tolist()


# Bs / Bf: power-law / fast decisions on instrument i (row) per trade of instrument j (column); c, g: Lomax scale (s)
# and exponent per parent instrument; fast: fast-delay law; m: exogenous decision rate (1/s); day: daily shape;
# level: activity level; burst: burst law. Seeds are pre-registered (development 31-33, hidden 4451-4456).
SPECS = {
    "dev/dataset_1": dict(
        seed=31, Bs=[[.20, .04, .00], [.05, .16, .03], [.00, .08, .18]],
        Bf=[[.03, .08, .05], [.07, .02, .06], [.04, .07, .03]], c=[4, 8, 5], g=[.5, .7, .6],
        fast=dict(form="lognorm", med=.09, sdl=.5), m=[.0011, .0010, .0011],
        day=dict(a1=[0.3, 0.25, 0.35], p1=[15, 16, 14], a2=[0.075, 0.05, 0.1], p2=[3, 5, 4]),
        level=dict(form="jump", sd=.6, tau=1800),
        burst=dict(p=.25, law="poisson", nu=2.0, mix=_rows([[8, 1.5, .5], [1, 7, 2], [.5, 1.5, 8]]),
                   delay="exp", scale=.6)),
    "dev/dataset_2": dict(
        seed=32, Bs=[[.20, .03, .03], [.03, .17, .05], [.05, .03, .17]],
        Bf=[[.02, .10, .06], [.09, .02, .04], [.05, .05, .02]], c=[3, 7, 12], g=[.45, .6, .8],
        fast=dict(form="unif"), m=[.0009, .0009, .0008],
        day=dict(a1=[0.25, 0.35, 0.2], p1=[16, 15, 17], a2=[0.1, 0.05, 0.075], p2=[9, 2, 6]),
        level=dict(form="logou", sd=.6, tau=2400),
        burst=dict(p=.22, law="geom", nmean=3.0, mix=_rows([[7, 2, 1], [2, 7, 1], [1, 1, 8]]), delay="unif")),
    "dev/dataset_3": dict(
        seed=33, Bs=[[.10, .08, .00], [.03, .05, .03], [.06, .04, .12]],
        Bf=[[.03, .09, .02], [.08, .02, .06], [.02, .07, .03]], c=[5, 3.5, 10], g=[.6, .45, .75],
        fast=dict(form="gamma", k=3.0, mean=.18), m=[.0010, .0011, .0010],
        day=dict(a1=[0.35, 0.33, 0.3], p1=[14, 15, 16], a2=[0.05, 0.075, 0.05], p2=[2, 8, 4]),
        level=dict(form="semimarkov", sd=.65, tau=2000),
        burst=dict(p=.30, law="fixed", nmax=6, mix=_rows([[6, 3, 1], [1, 8, 1], [2, 2, 6]]), delay="beta",
                   a=2.0, b=3.0)),
    "hidden/dataset_1": dict(
        seed=4451, Bs=[[.18, .03, .05], [.05, .15, .00], [.03, .08, .14]],
        Bf=[[.03, .09, .06], [.08, .03, .05], [.05, .07, .02]], c=[3, 6, 4], g=[.5, .7, .6],
        fast=dict(form="lognorm", med=.08, sdl=.55), m=[.0010, .0010, .0011],
        day=dict(a1=[0.35, 0.25, 0.35], p1=[15, 14, 16], a2=[0.075, 0.1, 0.05], p2=[4, 7, 2]),
        level=dict(form="jump", sd=.6, tau=2700),
        burst=dict(p=.25, law="poisson", nu=2.0, mix=_rows([[7, 2, 1], [1.5, 7, 1.5], [1, 2, 7]]),
                   delay="exp", scale=.5)),
    "hidden/dataset_2": dict(
        seed=4452, Bs=[[.25, .03, .00], [.03, .19, .03], [.00, .03, .22]],
        Bf=[[.00, .10, .07], [.09, .00, .08], [.06, .10, .00]], c=[2.5, 5, 12], g=[.42, .6, .85],
        fast=dict(form="unif"), m=[.0008, .0009, .0008],
        day=dict(a1=[0.2, 0.3, 0.25], p1=[17, 16, 15], a2=[0.05, 0.075, 0.1], p2=[8, 3, 11]),
        level=dict(form="logou", sd=.65, tau=3000),
        burst=dict(p=.22, law="geom", nmean=2.8, mix=_rows([[8, 1, 1], [2, 6, 2], [1, 1.5, 7.5]]), delay="unif")),
    "hidden/dataset_3": dict(
        seed=4453, Bs=[[.12, .07, .00], [.09, .15, .00], [.00, .00, .06]],
        Bf=[[.03, .08, .06], [.07, .03, .07], [.06, .06, .03]], c=[4, 3, 8], g=[.55, .45, .7],
        fast=dict(form="gamma", k=2.5, mean=.15), m=[.0009, .0008, .0012],
        day=dict(a1=[0.4, 0.35, 0.3], p1=[14, 15, 13], a2=[0.1, 0.05, 0.075], p2=[5, 9, 1]),
        level=dict(form="semimarkov", sd=.6, tau=1600),
        burst=dict(p=.20, law="fixed", nmax=8, mix=_rows([[5, 3, 2], [2, 6, 2], [1, 2, 7]]), delay="beta",
                   a=3.0, b=2.0)),
    "hidden/dataset_4": dict(
        seed=4454, Bs=[[.07, .00, .03], [.03, .08, .00], [.00, .03, .10]],
        Bf=[[.04, .09, .07], [.08, .04, .06], [.06, .09, .04]], c=[5, 3, 7], g=[.6, .5, .7],
        fast=dict(form="twopeak", med1=.04, med2=.25, sdl=.35, w1=.5), m=[.0014, .0013, .0015],
        day=dict(a1=[0.3, 0.3, 0.3], p1=[15, 13, 17], a2=[0.1, 0.1, 0.1], p2=[6, 6, 6]),
        level=dict(form="jump", sd=.55, tau=1500),
        burst=dict(p=.33, law="geom", nmean=2.6, mix=_rows([[9, .5, .5], [1, 8, 1], [1.5, .5, 8]]),
                   delay="exp", scale=.3)),
    "hidden/dataset_5": dict(
        seed=4455, Bs=[[.14, .05, .00], [.05, .11, .05], [.00, .07, .14]],
        Bf=[[.05, .11, .06], [.10, .04, .09], [.05, .10, .05]], c=[9, 2.5, 4], g=[.8, .45, .6],
        fast=dict(form="lognorm", med=.2, sdl=.45), m=[.0010, .0010, .0010],
        day=dict(a1=[0.2, 0.35, 0.4], p1=[13, 17, 15], a2=[0.05, 0.1, 0.075], p2=[0, 6, 9]),
        level=dict(form="logou", sd=.6, tau=2000),
        burst=dict(p=.28, law="poisson", nu=1.5, mix=_rows([[6, 2, 2], [2, 7, 1], [2, 1, 7]]), delay="beta",
                   a=1.5, b=4.0)),
    "hidden/dataset_6": dict(
        seed=4456, Bs=[[.09, .14, .00], [.00, .09, .14], [.14, .00, .09]],
        Bf=[[.02, .05, .03], [.03, .02, .05], [.05, .03, .02]], c=[2.2, 6, 16], g=[.45, .65, .88],
        fast=dict(form="gamma", k=4.0, mean=.1), m=[.0010, .0010, .0010],
        day=dict(a1=[0.35, 0.35, 0.35], p1=[16, 16, 16], a2=[0.075, 0.075, 0.075], p2=[10, 10, 10]),
        level=dict(form="semimarkov", sd=.7, tau=3600),
        burst=dict(p=.25, law="fixed", nmax=7, mix=_rows([[7, 2, 1], [1, 7, 2], [2, 1, 7]]), delay="unif")),
}


def day_shape(hour, d, i):
    w = 2.0 * np.pi / 24.0
    return 1.0 + d["a1"][i] * np.cos(w * (hour - d["p1"][i])) + d["a2"][i] * np.cos(2.0 * w * (hour - d["p2"][i]))


def lomax_delays(rng, c, g, n):
    """n draws from the shifted truncated Lomax law on [D0, L_CUT] (inverse CDF)."""
    z = 1.0 - (1.0 + (L_CUT - D0) / c) ** (-g)
    return D0 + c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def _fast_raw(rng, fl, k):
    if fl["form"] == "unif":
        return rng.uniform(F_LO, F_HI, k)
    if fl["form"] == "lognorm":
        return fl["med"] * np.exp(fl["sdl"] * rng.normal(size=k))
    if fl["form"] == "gamma":
        return rng.gamma(fl["k"], fl["mean"] / fl["k"], k)
    first = rng.uniform(size=k) < fl["w1"]
    return np.where(first, fl["med1"], fl["med2"]) * np.exp(fl["sdl"] * rng.normal(size=k))


def fast_delays(rng, fl, n):
    """n draws from the fast law: the stated form restricted to [F_LO, F_HI] (rejection)."""
    out = np.empty(0)
    while out.size < n:
        x = _fast_raw(rng, fl, 2 * (n - out.size) + 8)
        out = np.r_[out, x[(x >= F_LO) & (x <= F_HI)]]
    return out[:n]


def level_path(rng, lev):
    """Piecewise-constant level on [0, T_END): (breakpoints starting at 0, values), mean 1."""
    sd, tau, form = lev["sd"], lev["tau"], lev["form"]
    if form == "logou":
        dt = 10.0
        n = int((T_END + BURN) / dt)
        a = np.exp(-dt / tau)
        e = rng.normal(0.0, sd * np.sqrt(1.0 - a * a), n)
        x = np.empty(n)
        x[0] = sd * rng.normal()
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


def n_legs(rng, bl):
    if bl["law"] == "poisson":
        return 1 + int(rng.poisson(bl["nu"]))
    if bl["law"] == "geom":
        return int(rng.geometric(1.0 / bl["nmean"]))
    return int(rng.integers(1, bl["nmax"] + 1))


def legs_moments(bl):
    """Mean and variance of the number of legs of a burst."""
    if bl["law"] == "poisson":
        return 1.0 + bl["nu"], bl["nu"]
    if bl["law"] == "geom":
        q = 1.0 / bl["nmean"]
        return bl["nmean"], (1.0 - q) / q ** 2
    k = bl["nmax"]
    return (1.0 + k) / 2.0, (k * k - 1.0) / 12.0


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
    """Cluster representation. kind: 0 exogenous primary, 1 leg of an exogenous decision, 2 slow-evoked primary,
    3 leg of a slow-evoked decision, 4 fast-evoked primary, 5 leg of a fast-evoked decision."""
    Bs, Bf, bl = np.asarray(spec["Bs"], float), np.asarray(spec["Bf"], float), spec["burst"]
    T, I, K = [], [], []

    def decision(t0, i, kind):
        T.append(t0); I.append(i); K.append(kind)
        new = [len(T) - 1]
        if rng.uniform() < bl["p"]:
            n = n_legs(rng, bl)
            for r, dl in zip(rng.choice(D, n, p=bl["mix"][i]), leg_delays(rng, bl, n)):
                if t0 + dl < T_END:
                    T.append(t0 + dl); I.append(int(r)); K.append(kind + 1); new.append(len(T) - 1)
        return new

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
                if ns:
                    for dl in lomax_delays(rng, spec["c"][j], spec["g"][j], ns):
                        if tk + dl < T_END:
                            nxt += decision(tk + dl, i, 2)
                if nf:
                    for dl in fast_delays(rng, spec["fast"], nf):
                        if tk + dl < T_END:
                            nxt += decision(tk + dl, i, 4)
        frontier = nxt
    T = np.round(np.asarray(T), 3); I = np.asarray(I, np.int64); K = np.asarray(K, np.int64)
    o = np.lexsort((I, T))
    return T[o], I[o], K[o]


def matrices(spec):
    bl = spec["burst"]
    B = np.asarray(spec["Bs"], float) + np.asarray(spec["Bf"], float)
    M = bl["p"] * legs_moments(bl)[0] * np.asarray(bl["mix"], float).T
    return B, M, (np.eye(D) + M) @ B


def truth_record(spec, T, I, K):
    B, M, A = matrices(spec)
    Bf = np.asarray(spec["Bf"], float)
    return {
        "branching_matrix": A.round(12).tolist(),
        "spectral_radius": round(float(np.max(np.abs(np.linalg.eigvals(A)))), 12),   # identical on every LAPACK
        "endogenous_fraction": [float(np.isin(K[I == i], (2, 3, 4, 5)).mean()) for i in range(D)],
        "fast_share": (Bf.sum(0) / B.sum(0)).round(12).tolist(),
        "decision_matrix": B.round(12).tolist(), "leg_matrix": M.round(12).tolist(),
        "leg_share": [float(np.isin(K[I == i], (1, 3, 5)).mean()) for i in range(D)],
        "fast_primary_share": [float((K[I == i] == 4).mean()) for i in range(D)],
        "n_trades": int(len(T)), "n_by_instrument": np.bincount(I, minlength=D).tolist(),
        "spec": spec,
    }


def write_dataset(folder, T, I, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        fh.write(f"{0.0:.3f},{T_END:.3f}\n")
    with open(folder / f"{prefix}trades.csv", "w", newline="\n") as fh:
        fh.write("time,instrument\n")
        fh.writelines(f"{t:.3f},{r}\n" for t, r in zip(T, I))


def facts():
    """Per-specification facts used by the instruction and the README (exact, no simulation)."""
    hours = np.linspace(0.0, 24.0, 24 * 3600 + 1)
    for name, spec in SPECS.items():
        B, M, A = matrices(spec)
        d = spec["day"]
        ratio = 0.0
        for i in range(D):
            s = day_shape(hours, d, i)
            w = 3600                                    # one hour at 1-s resolution, cyclic
            ss = np.r_[s, s[1:w + 1]]
            mx = np.array([ss[k:k + w + 1].max() for k in range(0, 24 * 3600, 60)])
            mn = np.array([ss[k:k + w + 1].min() for k in range(0, 24 * 3600, 60)])
            ratio = max(ratio, float((mx / mn).max()))
        lev = spec["level"]
        cv = float(np.sqrt(np.exp(lev["sd"] ** 2) - 1.0))
        mu = np.asarray(spec["m"])
        lam = np.linalg.solve(np.eye(D) - A, (np.eye(D) + M) @ mu)       # stationary trade rates
        bl = spec["burst"]
        mean_n, var_n = legs_moments(bl)
        Bf = np.asarray(spec["Bf"])
        day_pt = max(float(day_shape(hours, d, i).max() / day_shape(hours, d, i).min()) for i in range(D))

        def plaw_cdf(x, c, g):
            return (1.0 - (1.0 + (x - D0) / c) ** (-g)) / (1.0 - (1.0 + (L_CUT - D0) / c) ** (-g))
        m05 = [plaw_cdf(0.5, c, g) for c, g in zip(spec["c"], spec["g"])]
        m2 = [plaw_cdf(2.0, c, g) for c, g in zip(spec["c"], spec["g"])]
        if bl["law"] == "poisson":
            from math import exp, factorial
            p8 = 1.0 - sum(exp(-bl["nu"]) * bl["nu"] ** k / factorial(k) for k in range(8))
        elif bl["law"] == "geom":
            p8 = (1.0 - 1.0 / bl["nmean"]) ** 8
        else:
            p8 = max(0.0, (bl["nmax"] - 8) / bl["nmax"])
        cross = 1.0 - float(np.mean(np.diag(np.asarray(bl["mix"]))))
        print(f"{name:17s} rho={max(abs(np.linalg.eigvals(A))):.3f} fast_share={np.round(Bf.sum(0) / B.sum(0), 3)} "
              f"fast_per_trade={np.round(Bf.sum(0), 3)} trades~{int(lam.sum() * T_END)} "
              f"shape_ratio_1h={ratio:.3f} day_peak_trough={day_pt:.2f} level_cv={cv:.3f} "
              f"exo_per_day={np.round(mu * DAY, 0)} legs E={mean_n:.2f} var={var_n:.2f} P(n>8)={p8:.3f} "
              f"p={bl['p']} cross_legs={cross:.2f} plaw<0.5s={min(m05):.3f}-{max(m05):.3f} "
              f"plaw<2s={min(m2):.3f}-{max(m2):.3f}")


def run_one(name, out, offset=0):
    spec = SPECS[name]
    T, I, K = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out)
    write_dataset(out, T, I)
    rec = truth_record(spec, T, I, K)
    rec["seed_offset"] = offset
    (out / "truth.json").write_text(json.dumps(rec, indent=1), encoding="utf-8", newline="\n")
    return rec


def main(out_dir):
    out_dir = Path(out_dir)
    hidden, dev = {}, {}
    for name, spec in SPECS.items():
        T, I, K = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        if kind == "dev":
            write_dataset(out_dir / "environment" / "data" / ds, T, I)
            rec = dev[ds] = truth_record(spec, T, I, K)
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(out_dir / "tests" / "data" / ds, T, I, prefix="hidden_")
            rec = hidden[ds] = truth_record(spec, T, I, K)
        print(f"{name:17s} trades={rec['n_trades']:6d} rho={rec['spectral_radius']:.3f} "
              f"f={np.round(rec['endogenous_fraction'], 3)} fast={np.round(rec['fast_share'], 3)}")
    (out_dir / "tests" / "data").mkdir(parents=True, exist_ok=True)
    with open(out_dir / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps({k: {x: v[x] for x in ("branching_matrix", "spectral_radius", "endogenous_fraction",
                                                    "fast_share")} for k, v in hidden.items()}, indent=1))
    with open(out_dir / "dev_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(dev, indent=1))
    with open(out_dir / "hidden_truth_full.json", "w", newline="\n") as fh:
        fh.write(json.dumps(hidden, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--facts"]:
        facts()
        sys.exit(0)
    only, off = None, 0
    for flag in ("--only", "--seed-offset"):
        if flag in args:
            k = args.index(flag)
            val = args[k + 1]
            del args[k:k + 2]
            if flag == "--only":
                only = val
            else:
                off = int(val)
    if len(args) != 1:
        sys.exit(__doc__)
    if only:
        r = run_one(only, args[0], off)
        print(only, r["n_trades"], round(r["spectral_radius"], 3), np.round(r["endogenous_fraction"], 3))
    else:
        main(args[0])

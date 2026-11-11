"""Synthetic trade records for impact-weighted-reflexivity.

One dataset = the trades of three instruments k = 0, 1, 2 of one exchange that trades around the clock, over a
continuous record of 30 days; trade times in seconds from 00:00 of the first day (millisecond resolution) and the
notional value of every trade in thousands of USDT (4 decimals).

Generative model, simulated in its cluster (branching) representation so that every trade carries its decision and
its cause:

  * Decisions. Every trade belongs to one trading decision; the decision's first trade is its PRIMARY trade. With
    probability p a decision is executed as a burst (an execution bot sending one decision as several marketable
    orders on the same side, with hedge legs on the other pairs): n >= 1 LATER trades follow the primary trade at
    delays in [0.01, 2] s (true times); n follows a count law (poisson: 1 + Poisson(nu); geom: geometric with mean
    nmean; fixed: uniform on 1..nmax), each later trade's instrument is drawn from row i of a mixing matrix (i = the
    primary trade's instrument), each delay from one delay law (exp, unif, beta). Later trades never lead bursts.
    None of this depends on time, level, value or cause.
  * Values. Every trade's notional value is 5 USDT (the venue's minimum notional) plus a draw from a law that
    depends only on the trade's instrument (forms per dataset: lognormal, gamma, or a log-normal body with a 12 %
    Pareto tail of index 1.7), independently of its role, time, cause and of every other draw.
  * Impact weight. A decision walks fresh depth of each book it trades in (the books refill between decisions):
    with S the summed value of the earlier trades of the same decision ON THE SAME INSTRUMENT and v the trade's
    value, the trade's impact weight is w = (S + v)^alpha - S^alpha, in (thousand USDT)^alpha (the first trade of a
    decision on an instrument: w = v^alpha), so the trades of a decision with value Q_k on instrument k have weights
    summing to Q_k^alpha. Idealisations: within a decision the impact does not decay; impact of different decisions
    does not add up, even when they overlap in time.
  * Exogenous decisions on instrument i: a Cox process with intensity L_i(t) m_i s_i(hour of day), s_i a daily
    shape of mean 1 (one or two harmonics; stated bound: within any hour its largest value is at most 1.8 times
    its smallest)
    and L_i a hidden activity level, mean 1, exogenous, independent between instruments, same law for the three:
        jump        Markov jump: a fresh log-normal level at the times of a Poisson process (mean spacing tau)
        logou       exp of a stationary Ornstein-Uhlenbeck process (correlation time tau), constant on a 10-s grid
        semimarkov  gamma(shape 3) regimes with mean length tau, a fresh log-normal level per regime
    started three hours before the record so that it is stationary at time 0. Every form satisfies
    corr(L(t), L(t + u)) >= 1 - u / 1200 for u >= 30 s (jump / semimarkov: corr = P(no switch in u) >= 1 - u / tau
    with tau >= 1500; logou: corr >= 1 - s (u + 10) with s = kappa / tau, kappa = sd^2 e^{sd^2} / (e^{sd^2} - 1),
    checked per dataset by facts.py). SD(L) <= 0.9 mean.
  * Evoked decisions. Every trade (whatever its role) of instrument j with weight w evokes Poisson(B[i, j] w)
    decisions on instrument i, whose primary trades follow it at delays from the truncated Lomax density
        g_j(s) proportional to (1 + s / c_j)^(-(1 + gamma_j)),  0 <= s <= 600 s
    (stated class bounds 2 <= c_j <= 20 s, 0.4 <= gamma_j <= 0.9).
  * Cause inheritance. All trades of an evoked decision are endogenous; all trades of an exogenous decision are
    exogenous. Trades after the end of the record are not recorded; nothing exists before time 0.

Ground truth per dataset: the matrix B and the exponent alpha (parameters of the generator) and the realised
endogenous fraction of every instrument (share of endogenous trades among its recorded trades, from the cause
labels). Nothing is fitted; the oracle plays no part. All randomness comes from fixed per-dataset seeds; with
numpy 1.26.4 a run reproduces every file byte for byte.

Usage:
  python generate_data.py <out_dir> [--dev-truth FILE] [--only NAME] [--seed-offset K]
      writes <out_dir>/environment/data/dataset_{1,2,3}/, <out_dir>/tests/data/hidden_{1..6}/ and
      <out_dir>/tests/data/ground_truth.json; --dev-truth also writes the development truth;
      --only NAME --seed-offset K writes one specification with seed + 1000 K into <out_dir> (calibration).
"""
import json
import sys
from pathlib import Path

import numpy as np

D = 3
DAY = 86400.0
N_DAYS = 30
T_END = N_DAYS * DAY
SUPPORT = 600.0
WIN_LO, WIN_HI = 0.01, 2.0
WARMUP = 3 * 3600.0
LOG_GRID_DT = 10.0
MIN_NOTIONAL = 0.005          # 5 USDT: the venue's minimum order notional


def sym_mix(d):
    o = (1.0 - d) / 2.0
    return [[d, o, o], [o, d, o], [o, o, d]]


# B: evoked decisions per unit impact weight, (thousand USDT)^alpha (rows: instrument of the evoked decision;
# columns: instrument of the evoking trade). alpha: impact exponent. c, g: Lomax scale (s) and tail exponent per
# evoking instrument. m: base rate of exogenous decisions (per s). shape: harmonics (amplitude, peak hour, period in
# hours) per instrument. level: (form, log-sd, tau s). value: (form, per-instrument scale, shape parameter), plus the
# venue's 5-USDT minimum notional. burst: execution law (p, count law, hedge-leg instrument matrix, delay law).
SPECS = {
    "dev/dataset_1": dict(
        seed=7101, B=[[.28, .07, .00], [.06, .24, .05], [.00, .09, .26]], alpha=.45, c=[4, 9, 6], g=[.5, .7, .6],
        m=[.00105, .00094, .00105], shape=[[(.45, 15, 24)], [(.4, 16, 24)], [(.5, 14, 24)]],
        level=("jump", .6, 1800), value=("lognormal", [.5, .35, .7], 1.3),
        burst=dict(p=.4, law="poisson", nu=1.6, mix=sym_mix(.8), delay="exp", scale=.6)),
    "dev/dataset_2": dict(
        seed=7102, B=[[.30, .05, .03], [.05, .26, .07], [.07, .05, .28]], alpha=.60, c=[3, 7, 14], g=[.4, .6, .8],
        m=[.00088, .00099, .00088], shape=[[(.4, 16, 24), (.12, 9, 12)], [(.45, 15, 24)], [(.35, 17, 24), (.1, 10, 12)]],
        level=("logou", .55, 2400), value=("gamma", [.7, .6, .9], 1.6),
        burst=dict(p=.45, law="geom", nmean=2.6, mix=[[.8, .15, .05], [.1, .75, .15], [.05, .15, .8]], delay="unif")),
    "dev/dataset_3": dict(
        seed=7103, B=[[.21, .14, .00], [.05, .13, .05], [.11, .07, .23]], alpha=.35, c=[5, 3.5, 11], g=[.6, .45, .75],
        m=[.00099, .00099, .00088], shape=[[(.5, 14, 24)], [(.45, 15, 24), (.12, 8, 12)], [(.45, 16, 24)]],
        level=("semimarkov", .65, 2000), value=("lnpareto", [.35, .6, .45], 1.2),
        burst=dict(p=.5, law="fixed", nmax=5, mix=sym_mix(.7), delay="beta", a=2.0, b=3.0)),
    "hidden/dataset_1": dict(
        seed=7201, B=[[.26, .05, .07], [.07, .23, .00], [.03, .11, .21]], alpha=.42, c=[3, 6, 4], g=[.5, .7, .6],
        m=[.00099, .00099, .0011], shape=[[(.45, 15, 24)], [(.4, 14, 24)], [(.5, 16, 24), (.1, 7, 12)]],
        level=("jump", .6, 2700), value=("lognormal", [.4, .6, .5], 1.4),
        burst=dict(p=.45, law="poisson", nu=1.8, mix=[[.8, .12, .08], [.08, .85, .07], [.15, .1, .75]], delay="exp",
                   scale=.5)),
    "hidden/dataset_2": dict(
        seed=7202, B=[[.37, .05, .00], [.05, .31, .05], [.00, .05, .33]], alpha=.40, c=[2.5, 5, 12], g=[.42, .6, .85],
        m=[.00121, .00132, .00121], shape=[[(.35, 17, 24)], [(.45, 16, 24), (.12, 10, 12)], [(.4, 15, 24)]],
        level=("logou", .65, 3000), value=("gamma", [.8, .8, .6], 1.3),
        burst=dict(p=.35, law="geom", nmean=2.8, mix=sym_mix(.85), delay="unif")),
    "hidden/dataset_3": dict(
        seed=7203, B=[[.22, .11, .00], [.14, .24, .00], [.00, .00, .17]], alpha=.35, c=[4, 3, 8], g=[.55, .45, .7],
        m=[.00077, .00066, .0011], shape=[[(.5, 14, 24)], [(.5, 15, 24)], [(.4, 13, 24), (.12, 6, 12)]],
        level=("semimarkov", .6, 1600), value=("lnpareto", [.4, .35, .6], 1.2),
        burst=dict(p=.55, law="fixed", nmax=6, mix=[[.7, .25, .05], [.25, .7, .05], [.05, .05, .9]], delay="beta",
                   a=3.0, b=2.0)),
    "hidden/dataset_4": dict(
        seed=7204, B=[[.23, .00, .08], [.08, .23, .00], [.00, .08, .26]], alpha=.45, c=[5, 3, 7], g=[.6, .5, .7],
        m=[.0011, .00099, .00121], shape=[[(.45, 15, 24), (.12, 9, 12)], [(.45, 15, 24)], [(.45, 15, 24)]],
        level=("jump", .55, 1500), value=("lognormal", [.5, .5, .55], 1.2),
        burst=dict(p=.55, law="poisson", nu=1.4, mix=sym_mix(.85), delay="exp", scale=.8)),
    "hidden/dataset_5": dict(
        seed=7205, B=[[.29, .09, .00], [.09, .24, .09], [.00, .14, .29]], alpha=.50, c=[9, 2.5, 4], g=[.8, .45, .6],
        m=[.0011, .0011, .0011], shape=[[(.3, 12, 24)], [(.45, 18, 24)], [(.5, 15, 24), (.1, 4, 12)]],
        level=("logou", .6, 2000), value=("gamma", [.9, .5, .7], 2.0),
        burst=dict(p=.4, law="geom", nmean=3.0, mix=[[.75, .2, .05], [.05, .75, .2], [.2, .05, .75]],
                   delay="unif")),
    "hidden/dataset_6": dict(
        seed=7206, B=[[.23, .02, .00], [.20, .18, .00], [.14, .10, .18]], alpha=.30, c=[2.2, 6, 16], g=[.45, .65, .88],
        m=[.00121, .00077, .00066], shape=[[(.45, 16, 24)], [(.45, 16, 24), (.12, 11, 12)], [(.45, 16, 24)]],
        level=("semimarkov", .7, 3600), value=("lnpareto", [.6, .45, .4], 1.3),
        burst=dict(p=.45, law="fixed", nmax=5, mix=[[.8, .15, .05], [.1, .8, .1], [.05, .15, .8]], delay="exp",
                   scale=.4)),
}


def lomax_delays(rng, c, g, n):
    """n draws from the truncated Lomax density on [0, SUPPORT] (inverse CDF)."""
    z = 1.0 - (1.0 + SUPPORT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def daily_shape(hour, harmonics):
    s = np.ones_like(np.asarray(hour, float))
    for amp, peak, period in harmonics:
        s = s + amp * np.cos(2.0 * np.pi * (hour - peak) / period)
    return s


def level_path(rng, level):
    """Piecewise-constant level on [0, T_END): (breakpoints starting at 0, values), mean 1."""
    form, sd, tau = level
    if form == "logou":
        n = int((T_END + WARMUP) / LOG_GRID_DT)
        a = np.exp(-LOG_GRID_DT / tau)
        x = np.empty(n)
        x[0] = sd * rng.normal()
        e = rng.normal(0.0, sd * np.sqrt(1.0 - a * a), n)
        for k in range(1, n):
            x[k] = a * x[k - 1] + e[k]
        skip = int(WARMUP / LOG_GRID_DT)
        return np.arange(n - skip) * LOG_GRID_DT, np.exp(x[skip:] - 0.5 * sd * sd)
    ts = [-WARMUP]
    while ts[-1] < T_END:
        ts.append(ts[-1] + (rng.exponential(tau) if form == "jump" else rng.gamma(3.0, tau / 3.0)))
    ts = np.asarray(ts[:-1])
    lv = np.exp(sd * rng.normal(0.0, 1.0, len(ts)) - 0.5 * sd * sd)
    first = np.searchsorted(ts, 0.0, side="right") - 1
    ts, lv = ts[first:].copy(), lv[first:]
    ts[0] = 0.0
    return ts, lv


def later_count(rng, bl):
    if rng.uniform() >= bl["p"]:
        return 0
    if bl["law"] == "poisson":
        return 1 + int(rng.poisson(bl["nu"]))
    if bl["law"] == "geom":
        return int(rng.geometric(1.0 / bl["nmean"]))
    return int(rng.integers(1, bl["nmax"] + 1))


def later_delays(rng, bl, n):
    span = WIN_HI - WIN_LO
    if bl["delay"] == "exp":
        s = bl["scale"]
        x = -s * np.log(1.0 - rng.uniform(0.0, 1.0, n) * (1.0 - np.exp(-span / s)))
    elif bl["delay"] == "unif":
        x = rng.uniform(0.0, span, n)
    else:
        x = span * rng.beta(bl["a"], bl["b"], n)
    return WIN_LO + x


def draw_values(rng, value, inst):
    """Notional values (thousands of USDT) of trades on instruments `inst`: 5 USDT (minimum notional) plus a draw
    from the dataset's law, rounded to 0.1 USDT."""
    form, scale, par = value
    sc = np.asarray(scale, float)[inst]
    n = len(inst)
    if form == "lognormal":                      # scale = median, par = log-sd
        x = sc * np.exp(par * rng.normal(0.0, 1.0, n))
    elif form == "gamma":                        # scale = mean, par = shape
        x = rng.gamma(par, sc / par, n)
    else:                                        # lnpareto: log-normal body (median scale, log-sd par),
        body = sc * np.exp(par * rng.normal(0.0, 1.0, n))      # 12 % Pareto tail from 3 x median, index 1.7
        tail = 3.0 * sc * (1.0 - rng.uniform(0.0, 1.0, n)) ** (-1.0 / 1.7)
        x = np.where(rng.uniform(0.0, 1.0, n) < 0.12, tail, body)
    return np.round(MIN_NOTIONAL + x, 4)


def simulate(spec, rng):
    """Returns times, instruments, values, endogenous flag (0/1), role (0 primary, 1 later trade)."""
    B = np.asarray(spec["B"], float)
    al = float(spec["alpha"])
    bl = spec["burst"]
    mix = np.asarray(bl["mix"], float)
    T, I, V, E, R, W = [], [], [], [], [], []

    def decision(t0, i, endo):
        nl = later_count(rng, bl)
        if nl:
            tt = np.r_[t0, t0 + np.sort(later_delays(rng, bl, nl))]
            ii = np.r_[i, rng.choice(D, nl, p=mix[i])]
        else:
            tt = np.array([t0]); ii = np.array([i])
        vv = draw_values(rng, spec["value"], ii)
        ww = np.empty(len(vv))
        run = np.zeros(D)                     # value of the decision's earlier trades, per instrument
        for k in range(len(vv)):
            ww[k] = (run[ii[k]] + vv[k]) ** al - run[ii[k]] ** al
            run[ii[k]] += vv[k]
        out = []
        for k in range(len(tt)):
            if tt[k] < T_END:
                T.append(float(tt[k])); I.append(int(ii[k])); V.append(float(vv[k])); E.append(endo)
                R.append(0 if k == 0 else 1); W.append(float(ww[k])); out.append(len(T) - 1)
        return out

    front = []
    for i in range(D):
        ts, lv = level_path(rng, spec["level"])
        smax = 1.0 + sum(a for a, _, _ in spec["shape"][i])
        lam_max = lv.max() * spec["m"][i] * smax * 1.0001
        x = np.sort(rng.uniform(0.0, T_END, rng.poisson(lam_max * T_END)))
        lam = lv[np.searchsorted(ts, x, side="right") - 1] * spec["m"][i] * daily_shape((x % DAY) / 3600.0,
                                                                                       spec["shape"][i])
        for t0 in x[rng.uniform(0.0, 1.0, len(x)) < lam / lam_max]:
            front += decision(t0, i, 0)
    while front:
        nxt = []
        for k in front:
            j, tk, wk = I[k], T[k], W[k]
            for i in range(D):
                nc = rng.poisson(B[i, j] * wk)
                if nc:
                    for dl in lomax_delays(rng, spec["c"][j], spec["g"][j], nc):
                        if tk + dl < T_END:
                            nxt += decision(tk + dl, i, 1)
        front = nxt
    T = np.round(np.asarray(T), 3); I = np.asarray(I); V = np.asarray(V); E = np.asarray(E); R = np.asarray(R)
    order = np.lexsort((I, T))
    return T[order], I[order], V[order], E[order], R[order]


def truth_record(spec, times, inst, values, endo, role):
    return {
        "reaction_matrix": spec["B"],
        "impact_exponent": spec["alpha"],
        "endogenous_fraction": [float(endo[inst == i].mean()) for i in range(D)],
        "later_trade_share": [float(role[inst == i].mean()) for i in range(D)],
        "n_trades": int(len(times)), "n_by_instrument": np.bincount(inst, minlength=D).tolist(),
        "kernel": {"c": spec["c"], "gamma": spec["g"]}, "level": list(spec["level"]), "value": spec["value"],
        "burst": spec["burst"], "base_rate": spec["m"], "shape": spec["shape"], "seed": spec["seed"],
    }


def write_dataset(folder, times, inst, values, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        fh.write(f"{0.0:.3f},{T_END:.3f}\n")
    with open(folder / f"{prefix}trades.csv", "w", newline="\n") as fh:
        fh.write("time,instrument,value\n")
        for t, r, v in zip(times, inst, values):
            fh.write(f"{t:.3f},{r},{v:.4f}\n")


def run_one(name, out_dir, offset=0):
    """One specification with seed + 1000 * offset, written as a development-style folder with its truth."""
    spec = SPECS[name]
    t, i, v, e, r = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out_dir)
    write_dataset(out, t, i, v)
    rec = truth_record(spec, t, i, v, e, r)
    rec["seed_offset"] = offset
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    return rec


def main(out_dir, dev_truth_path=None):
    out_dir = Path(out_dir)
    hidden_truth, dev_truth = {}, {}
    for name, spec in SPECS.items():
        t, i, v, e, r = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        if kind == "dev":
            write_dataset(out_dir / "environment" / "data" / ds, t, i, v)
            rec = dev_truth[ds] = truth_record(spec, t, i, v, e, r)
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(out_dir / "tests" / "data" / ds, t, i, v, prefix="hidden_")
            rec = hidden_truth[ds] = truth_record(spec, t, i, v, e, r)
        print(f"{name:18s} trades={rec['n_trades']:6d} f={np.round(rec['endogenous_fraction'], 3)} "
              f"later={np.round(rec['later_trade_share'], 3)}")
    (out_dir / "tests" / "data").mkdir(parents=True, exist_ok=True)
    with open(out_dir / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(hidden_truth, indent=1))
    if dev_truth_path:
        with open(dev_truth_path, "w", newline="\n") as fh:
            fh.write(json.dumps(dev_truth, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    dev = only = None
    off = 0
    for flag in ("--dev-truth", "--only", "--seed-offset"):
        if flag in args:
            k = args.index(flag)
            val = args[k + 1]
            del args[k:k + 2]
            if flag == "--dev-truth":
                dev = val
            elif flag == "--only":
                only = val
            else:
                off = int(val)
    if len(args) != 1:
        sys.exit("usage: python generate_data.py <out_dir> [--dev-truth FILE] [--only NAME --seed-offset K]")
    if only:
        print(json.dumps(run_one(only, args[0], off))[:300])
    else:
        main(args[0], dev)

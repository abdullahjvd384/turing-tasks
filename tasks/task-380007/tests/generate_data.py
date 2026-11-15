"""Synthetic trade records for informed-trade-reflexivity.

Each dataset: the trades of three instruments (labels 0, 1, 2) on one venue that trades around the clock, a
continuous 30-day record, times in seconds from 00:00 of day 1 rounded to the millisecond.

Generative model (cluster representation, so every trade carries its decision and its cause):

  Decisions. Every trade belongs to one trading decision; the first trade of a decision is its PRIMARY trade.
  A decision is EXOGENOUS (driven by outside information) or EVOKED by one earlier trade, its PARENT.

  Exogenous decisions on instrument i form a Cox process with rate
        lambda_i(t) = m_i * s_i(hour of day) * C(t) * D_i(t),
  s_i(h) = 1 + a_i cos(2 pi (h - h_i) / 24) (mean 1, the same on every day). C is a COMMON factor shared by the
  three instruments, D_i an INSTRUMENT factor; the four factor paths are exogenous and mutually independent, the
  D_i share one law, every factor is log-normal with mean 1 and the same law at every time, and its form differs
  between datasets (and between C and the D_i):
        jump        a fresh log-normal value at the epochs of a Poisson process with mean spacing tau
        logou       exp of a stationary Ornstein-Uhlenbeck process with correlation time tau, held on a 10-s grid
        semimarkov  regimes of gamma(3) length with mean tau, a fresh log-normal value per regime
  corr(X(t), X(t + u)) >= 1 - u / 1200 for u >= 30 s holds for every factor X (jump / semimarkov: corr = P(no
  renewal in u) >= 1 - u / tau with tau >= 1500 s; logou: corr >= 1 - k (u + 10) / tau, k = s^2 e^{s^2} /
  (e^{s^2} - 1), checked numerically in solution/evidence/facts.txt). Factors start stationary (3 h warm-up).

  Bursts. Every decision, exogenous or evoked, is a BURST with probability p: n >= 1 further trades ("legs")
  follow its primary trade at delays in [0.01, 2] s on the true clock. The law of n (poisson: 1 + Poisson(nu);
  geom: geometric on {1, 2, ...} with mean nm; unif: uniform on {1, ..., nx}) is the same for every primary
  instrument and for both causes; given n, each leg's instrument is drawn from row mix[i] (i the primary
  instrument) and its delay from one law on the window (exp truncated, unif, beta), all independently. Legs never
  lead legs.

  Cause inheritance. Every trade has its decision's cause: trades of exogenous decisions are EXOGENOUS, trades of
  evoked decisions are ENDOGENOUS, with the decision's parent as their parent.

  Evocation (the new structure). A trade of instrument j at time t0 evokes decisions on instrument i at rate
        W * B[i][j] * g_j(t - t0),
  i.e. Poisson(W B[i][j]) evoked decisions with primary-trade delays from g_j, the truncated Lomax density
  proportional to (1 + s / c_j)^-(1 + gamma_j) on [0, 600] s (2 <= c_j <= 20, 0.4 <= gamma_j <= 0.9). W is the
  trade's weight, drawn once per trade, independently of everything else given the trade's cause: an exogenous
  trade has W = 1 with probability 1 - e and W = lam otherwise, an endogenous trade W = lam with probability
  1 - e and W = 1 otherwise (reacting traders read the cause of a print, wrongly with probability e; lam < 1).
  The specification gives the EFFECTIVE quantities: BX = E[W | exogenous] B (the mean response to an exogenous
  trade, before legs) and kappa = E[W | endogenous] / E[W | exogenous]; lam and B follow from (kappa, e):
        lam = (kappa (1 - e) - e) / ((1 - e) - e kappa),   B = BX / ((1 - e) + e lam).

  Record. Trades at or after 30 days are not recorded (and evoke nothing recorded); nothing exists before 0.

Ground truth (nothing is fitted; the reference plays no part):
  response_matrix  A_X = (I + M) BX, M[i][k] = p E[n] mix[k][i]: expected number of endogenous instrument-i trades
                   (every trade of every evoked decision) whose parent is one given EXOGENOUS instrument-j trade
                   (expectation over the parent's weight too);
  damping          kappa (an endogenous parent has kappa A_X in expectation);
  feedback_radius  spectral radius of A_N = kappa A_X;
  endogenous_fraction  realised share of endogenous trades among each instrument's recorded trades.
All randomness comes from fixed per-dataset seeds; with numpy 1.26.4 a run reproduces every file byte for byte.

usage:
  python generate_data.py OUT [--dev-truth FILE]          all nine datasets (dev into OUT/environment/data,
                                                          hidden into OUT/tests/data, ground_truth.json)
  python generate_data.py OUT --only NAME --seed-offset K one specification with seed + 1000 K and its truth.json
"""
import json
import sys
from pathlib import Path

import numpy as np

D = 3
DAY = 86400.0
T_END = 30 * DAY
CUT = 600.0
LEG_LO, LEG_HI = 0.01, 2.0
WARM = 3 * 3600.0


def _rows(*r):
    return [list(x) for x in r]


# BX: decision-level evocation by an EXOGENOUS trade, in expectation over its weight (row: instrument of the evoked
# decision, column: instrument of the parent); kappa: damping of an endogenous parent (ratio of expected weights);
# err: probability that a trade's cause is misread (its weight is the other cause's); c, g: Lomax scale (s) and tail exponent per parent
# instrument; m: exogenous decision rate (per s); a, h: daily shape; C / Dq: common / instrument factor (form,
# log-sd, tau in s); burst: p, size law, leg-instrument rows, delay law.
SPECS = {
    "dev/dataset_1": dict(
        seed=821, err=0.08, BX=[[.30, .08, .03], [.06, .26, .05], [.04, .09, .28]], kappa=.35,
        c=[4, 8, 5], g=[.5, .7, .6], m=[.00125, .00120, .00125], a=[.36, .24, .42], h=[15, 16, 14],
        C=dict(form="jump", sd=0.60, tau=2400), Dq=dict(form="logou", sd=0.30, tau=1900),
        burst=dict(p=.25, law="geom", nm=3.0, delay="unif",
                   mix=_rows((.75, .15, .10), (.12, .76, .12), (.10, .14, .76)))),
    "dev/dataset_2": dict(
        seed=822, err=0.12, BX=[[.24, .10, .00], [.10, .30, .06], [.06, .00, .22]], kappa=.25,
        c=[3, 6, 12], g=[.45, .6, .8], m=[.00130, .00135, .00135], a=[.30, .42, .24], h=[16, 15, 17],
        C=dict(form="logou", sd=0.62, tau=3000), Dq=dict(form="semimarkov", sd=0.28, tau=2000),
        burst=dict(p=.30, law="poisson", nu=1.5, delay="beta", ba=2.0, bb=3.0,
                   mix=_rows((.80, .10, .10), (.10, .80, .10), (.10, .10, .80)))),
    "dev/dataset_3": dict(
        seed=823, err=0.05, BX=[[.18, .16, .00], [.05, .12, .06], [.12, .08, .22]], kappa=.45,
        c=[5, 3.5, 11], g=[.6, .45, .75], m=[.00130, .00135, .00125], a=[.48, .48, .36], h=[14, 15, 16],
        C=dict(form="semimarkov", sd=0.58, tau=2000), Dq=dict(form="jump", sd=0.32, tau=1800),
        burst=dict(p=.35, law="unif", nx=5, delay="exp", scale=.6,
                   mix=_rows((.85, .10, .05), (.08, .84, .08), (.05, .10, .85)))),
    "hidden/dataset_1": dict(
        seed=8121, err=0.10, BX=[[.32, .05, .08], [.08, .28, .00], [.05, .12, .24]], kappa=.22,
        c=[3, 6, 4], g=[.5, .7, .6], m=[.00125, .00120, .00130], a=[.42, .30, .48], h=[15, 14, 16],
        C=dict(form="jump", sd=0.60, tau=2700), Dq=dict(form="jump", sd=0.30, tau=1800),
        burst=dict(p=.28, law="poisson", nu=1.8, delay="exp", scale=.5,
                   mix=_rows((.75, .15, .10), (.12, .75, .13), (.10, .15, .75)))),
    "hidden/dataset_2": dict(
        seed=8122, err=0.06, BX=[[.40, .05, .00], [.05, .34, .05], [.00, .05, .38]], kappa=.30,
        c=[2.5, 5, 12], g=[.42, .6, .85], m=[.00118, .00123, .00118], a=[.24, .36, .30], h=[17, 16, 15],
        C=dict(form="logou", sd=0.65, tau=3000), Dq=dict(form="logou", sd=0.30, tau=2400),
        burst=dict(p=.25, law="geom", nm=2.8, delay="unif",
                   mix=_rows((.80, .10, .10), (.10, .80, .10), (.12, .08, .80)))),
    "hidden/dataset_3": dict(
        seed=8123, err=0.14, BX=[[.26, .12, .05], [.14, .28, .04], [.06, .05, .12]], kappa=.50,
        c=[4, 3, 8], g=[.55, .45, .7], m=[.00110, .00100, .00140], a=[.48, .48, .36], h=[14, 15, 13],
        C=dict(form="semimarkov", sd=0.62, tau=1600), Dq=dict(form="logou", sd=0.28, tau=2400),
        burst=dict(p=.22, law="unif", nx=8, delay="beta", ba=3.0, bb=2.0,
                   mix=_rows((.65, .20, .15), (.15, .65, .20), (.20, .15, .65)))),
    "hidden/dataset_4": dict(
        seed=8124, err=0.08, BX=[[.16, .00, .06], [.06, .16, .00], [.00, .06, .20]], kappa=.40,
        c=[5, 3, 7], g=[.6, .5, .7], m=[.00175, .00165, .00180], a=[.36, .36, .36], h=[15, 15, 15],
        C=dict(form="jump", sd=0.60, tau=1500), Dq=dict(form="semimarkov", sd=0.32, tau=2000),
        burst=dict(p=.38, law="poisson", nu=1.4, delay="exp", scale=.8,
                   mix=_rows((.85, .08, .07), (.07, .85, .08), (.08, .07, .85)))),
    "hidden/dataset_5": dict(
        seed=8125, err=0.12, BX=[[.30, .10, .00], [.10, .26, .10], [.00, .16, .30]], kappa=.26,
        c=[9, 2.5, 4], g=[.8, .45, .6], m=[.00115, .00110, .00110], a=[.18, .42, .51], h=[12, 18, 15],
        C=dict(form="logou", sd=0.65, tau=2000), Dq=dict(form="jump", sd=0.30, tau=3000),
        burst=dict(p=.25, law="geom", nm=3.2, delay="unif",
                   mix=_rows((.60, .25, .15), (.20, .60, .20), (.15, .25, .60)))),
    "hidden/dataset_6": dict(
        seed=8126, err=0.15, BX=[[.10, .04, .04], [.30, .10, .03], [.30, .03, .10]], kappa=.45,
        c=[2.2, 6, 16], g=[.45, .65, .88], m=[.00140, .00105, .00105], a=[.48, .48, .48], h=[16, 16, 16],
        C=dict(form="semimarkov", sd=0.63, tau=3600), Dq=dict(form="logou", sd=0.30, tau=2000),
        burst=dict(p=.30, law="unif", nx=5, delay="exp", scale=.4,
                   mix=_rows((.80, .10, .10), (.10, .80, .10), (.10, .10, .80)))),
}


# ------------------------------------------------------------------------------------------------- laws

def lomax_draw(rng, c, g, n):
    """n delays from the Lomax density truncated to [0, CUT] (inverse CDF)."""
    zt = 1.0 - (1.0 + CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * zt) ** (-1.0 / g) - 1.0)


def daily(hour, a, h0):
    return 1.0 + a * np.cos(2.0 * np.pi * (hour - h0) / 24.0)


def factor_path(rng, fx, horizon):
    """Mean-1 log-normal factor, piecewise constant: (breakpoints starting at 0, values)."""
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
    """Mean and variance of the number of legs of one decision (0 if it is not a burst)."""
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


# ------------------------------------------------------------------------------------------------- simulation

# cause codes of the output: 0 exogenous primary, 1 leg of an exogenous decision, 2 evoked primary,
# 3 leg of an evoked decision
def weights(spec):
    """(lam, B): the weight of a trade read as endogenous and the per-unit-weight matrix, from the effective
    kappa, BX and the misreading probability e of the specification."""
    kap, e = float(spec["kappa"]), float(spec["err"])
    lam = (kap * (1.0 - e) - e) / ((1.0 - e) - e * kap)
    return lam, np.asarray(spec["BX"], float) / ((1.0 - e) + e * lam)


def simulate(spec, rng):
    wlo, BX = weights(spec)
    err = float(spec["err"])
    bl = spec["burst"]
    tt, ii, cc = [], [], []

    def execute(t0, i, endo):
        """Record the primary trade of a decision at (t0, i) and draw its burst; returns the new trade indices."""
        new = []
        if t0 < T_END:
            tt.append(t0); ii.append(i); cc.append(2 if endo else 0); new.append(len(tt) - 1)
        if rng.uniform() < bl["p"]:
            n = size_draw(rng, bl)
            for k, d in zip(rng.choice(D, n, p=bl["mix"][i]), delay_draw(rng, bl, n)):
                if t0 + d < T_END:
                    tt.append(t0 + d); ii.append(int(k)); cc.append(3 if endo else 1); new.append(len(tt) - 1)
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
            wave.extend(execute(t0, i, False))
    while wave:
        nxt = []
        for k in wave:
            j, tk = ii[k], tt[k]
            read_evoked = (cc[k] >= 2) != (rng.uniform() < err)     # the cause as read, wrong w.p. err
            w = wlo if read_evoked else 1.0
            for i in range(D):
                nc = rng.poisson(w * BX[i, j])
                if nc == 0:
                    continue
                for d in lomax_draw(rng, spec["c"][j], spec["g"][j], nc):
                    if tk + d < T_END:
                        nxt.extend(execute(tk + d, i, True))
        wave = nxt
    t = np.round(np.asarray(tt), 3); ins = np.asarray(ii, np.int64); cause = np.asarray(cc, np.int64)
    o = np.lexsort((ins, t))
    return t[o], ins[o], cause[o]


def response_matrix(spec):
    """A_X = (I + M) BX with M[i][k] = p E[n] mix[k][i] (instrument-i legs per decision on instrument k)."""
    bl = spec["burst"]
    m1 = size_moments(bl)[0]
    M = m1 * np.asarray(bl["mix"], float).T
    return (np.eye(D) + M) @ np.asarray(spec["BX"], float)


def truth_record(spec, t, ins, cause):
    AX = response_matrix(spec)
    AN = spec["kappa"] * AX
    mean_legs, var_legs = size_moments(spec["burst"])
    return {
        "response_matrix": AX.round(12).tolist(),
        "damping": spec["kappa"],
        "misreading": spec["err"], "weight_ratio": round(float(weights(spec)[0]), 12),
        "feedback_radius": round(float(np.max(np.abs(np.linalg.eigvals(AN)))), 12),   # 12 decimals: every LAPACK
        "response_radius": round(float(np.max(np.abs(np.linalg.eigvals(AX)))), 12),
        "endogenous_fraction": [float(np.isin(cause[ins == i], (2, 3)).mean()) for i in range(D)],
        "leg_share": [float(np.isin(cause[ins == i], (1, 3)).mean()) for i in range(D)],
        "n_trades": int(len(t)), "n_by_instrument": np.bincount(ins, minlength=D).tolist(),
        "legs_mean": mean_legs, "legs_variance": var_legs,
        "decision_matrix": spec["BX"], "kernel": {"c": spec["c"], "gamma": spec["g"]},
        "common_factor": spec["C"], "instrument_factor": spec["Dq"], "burst": spec["burst"],
        "base_rate": spec["m"], "amp": spec["a"], "peak": spec["h"], "seed": spec["seed"],
    }


def write_dataset(folder, t, ins, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        fh.write(f"{0.0:.3f},{T_END:.3f}\n")
    with open(folder / f"{prefix}trades.csv", "w", newline="\n") as fh:
        fh.write("time,instrument\n")
        fh.writelines(f"{a:.3f},{b}\n" for a, b in zip(t, ins))


def run_one(name, out_dir, offset=0):
    """One specification with seed + 1000 * offset, written as a development-style folder with its truth."""
    spec = SPECS[name]
    t, ins, cause = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out_dir).resolve()
    write_dataset(out, t, ins)
    rec = truth_record(spec, t, ins, cause)
    rec["seed_offset"] = offset
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    return rec


def main(out_dir, dev_truth_path=None):
    out_dir = Path(out_dir).resolve()
    hidden, dev = {}, {}
    for name, spec in SPECS.items():
        t, ins, cause = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        if kind == "dev":
            write_dataset(out_dir / "environment" / "data" / ds, t, ins)
            rec = dev[ds] = truth_record(spec, t, ins, cause)
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(out_dir / "tests" / "data" / ds, t, ins, prefix="hidden_")
            rec = hidden[ds] = truth_record(spec, t, ins, cause)
        print(f"{name:17s} n={rec['n_trades']:6d} kappa={rec['damping']:.2f} rhoX={rec['response_radius']:.3f} "
              f"rhoN={rec['feedback_radius']:.3f} f={np.round(rec['endogenous_fraction'], 3)} "
              f"legs={np.round(rec['leg_share'], 3)}")
    with open(out_dir / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(hidden, indent=1))
    if dev_truth_path:
        with open(Path(dev_truth_path).resolve(), "w", newline="\n") as fh:
            fh.write(json.dumps(dev, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    dev_path = only = None; off = 0
    for flag in ("--dev-truth", "--only", "--seed-offset"):
        if flag in args:
            k = args.index(flag); val = args[k + 1]; del args[k:k + 2]
            if flag == "--dev-truth":
                dev_path = val
            elif flag == "--only":
                only = val
            else:
                off = int(val)
    if len(args) != 1:
        sys.exit("usage: python generate_data.py OUT [--dev-truth FILE] [--only NAME --seed-offset K]")
    if only:
        print(json.dumps(run_one(only, args[0], off))[:400])
    else:
        main(args[0], dev_path)

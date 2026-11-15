"""Synthetic trade records for news-spike-reflexivity.

Each dataset: the trades of three instruments (labels 0, 1, 2: three trading pairs of one token on a venue that
trades around the clock), a continuous 30-day record, times in seconds from 00:00 of day 1 rounded to the
millisecond.

Generative model (cluster representation, so every trade carries its decision and its cause):

  Decisions. Every trade belongs to one trading decision; the first trade of a decision is its PRIMARY trade. A
  decision is BASE (exogenous, steady outside flow), NEWS-DRIVEN (exogenous, a response to an unrecorded news
  event) or EVOKED by one earlier trade, its PARENT.

  Base decisions on instrument i form a Cox process with rate
        m_i * s_i(hour of day) * C(t) * D_i(t),
  s_i(h) = 1 + a_i cos(2 pi (h - h_i) / 24). C is a COMMON factor shared by the three instruments, D_i an
  INSTRUMENT factor; the four factor paths are exogenous and mutually independent, the D_i share one law, every
  factor is log-normal with mean 1 and the same law at every time, and its form differs between datasets:
        jump        a fresh log-normal value at the epochs of a Poisson process with mean spacing tau
        logou       exp of a stationary Ornstein-Uhlenbeck process with correlation time tau, held on a 10-s grid
        semimarkov  regimes of gamma(3) length with mean tau, a fresh log-normal value per regime
  corr(X(t), X(t + u)) >= 1 - u / 1200 for u >= 30 s holds for every factor X (solution/evidence/facts.txt).
  Factors start stationary (3 h warm-up).

  News (the new structure). News events occur at the epochs of a homogeneous Poisson process of rate nu on
  [0, 30 days] (unrecorded). Event k has a size E_k (independent, one law with mean 1: lognormal / gamma /
  exponential) and, given E_k, starts Poisson(E_k load_i) news-driven decisions on instrument i, whose primary
  trades follow the event at independent delays from ONE response profile psi (the same for the three
  instruments): a non-increasing density on [0, 1800] s with psi(u) <= 1/30 per second, of one of the forms
        exp      exponential with mean theta, truncated at 1800 s
        pareto   proportional to (1 + u / theta)^-beta, truncated at 1800 s
        plateau  uniform on [0, w] with probability pw, otherwise the truncated exponential with mean theta
        twoexp   mixture of two truncated exponentials (means theta, theta2; weight pw on the first)
  News-driven decisions do not depend on the time of day, the factors or the trades.

  Bursts. Every decision (base, news-driven or evoked) is a BURST with probability p: n >= 1 further trades
  ("legs") follow its primary trade at delays in [0.01, 2] s on the true clock. The law of n (poisson:
  1 + Poisson(nu); geom: geometric on {1, 2, ...} with mean nm; unif: uniform on {1, ..., nx}) is the same for every
  primary instrument and every kind of decision; given n, each leg's instrument is drawn from row mix[i] (i the
  primary instrument) and its delay from one law on the window (exp truncated, unif, beta), all independently.
  Legs never lead legs.

  Cause inheritance. Every trade has its decision's cause: trades of base and news-driven decisions are EXOGENOUS,
  trades of evoked decisions are ENDOGENOUS, with the decision's parent as their parent.

  Evocation. A trade of instrument j at time t0 (whatever its role and cause) evokes Poisson(w B[i][j]) decisions on
  instrument i with primary-trade delays from g_j, the truncated Lomax density proportional to
  (1 + s / c_j)^-(1 + gamma_j) on [0, 600] s (2 <= c_j <= 20, 0.4 <= gamma_j <= 0.9). The weight w is 1 + kappa
  for a trade within NEWS_WINDOW = 600 s after a news event (0 < t0 - tau_k <= 600 for some k) and 1 otherwise:
  the market reacts more strongly right after news (0 <= kappa <= 1, one value per dataset).

  Record. Trades at or after 30 days are not recorded (and evoke nothing recorded); nothing exists before 0.

Ground truth (nothing is fitted; the reference plays no part):
  branching_matrix     A = (I + M) B, M[i][k] = p E[n] mix[k][i]: expected number of endogenous instrument-i
                       trades (every trade of every evoked decision) whose parent is one given instrument-j trade
                       outside the after-news windows (inside them the parent has (1 + kappa) A);
  spectral_radius      of A;
  endogenous_fraction  realised share of endogenous trades among each instrument's recorded trades;
  news_fraction        realised share of trades of news-driven decisions among each instrument's recorded trades.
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
NCUT = 1800.0
PSI_MAX = 1.0 / 30.0
NEWS_WINDOW = 600.0
LEG_LO, LEG_HI = 0.01, 2.0
WARM = 3 * 3600.0


def _rows(*r):
    return [list(x) for x in r]


# B: decision-level evocation (row: instrument of the evoked decision, column: instrument of the parent);
# c, g: Lomax scale (s) and tail exponent per parent instrument; m: base decision rate (per s); a, h: daily shape;
# C / Dq: common / instrument factor (form, log-sd, tau in s); news: rate (per s), size law, loads (expected
# news-driven decisions per unit size), profile; burst: p, size law, leg-instrument rows, delay law.
SPECS = {
    "dev/dataset_1": dict(
        seed=931, kappa=.50, B=[[0.148, 0.043, 0.017], [0.035, 0.139, 0.026], [0.017, 0.043, 0.148]], c=[4, 8, 5], g=[.5, .7, .6],
        m=[.00090, .00088, .00090], a=[.36, .24, .42], h=[15, 16, 14],
        C=dict(form="jump", sd=0.60, tau=2400), Dq=dict(form="logou", sd=0.30, tau=1900),
        news=dict(rate=6 / DAY, size="lognormal", sd=0.8, load=[7.0, 7.0, 7.0], profile="exp", theta=60.0),
        burst=dict(p=.25, law="geom", nm=3.0, delay="unif",
                   mix=_rows((.75, .15, .10), (.12, .76, .12), (.10, .14, .76)))),
    "dev/dataset_2": dict(
        seed=932, kappa=.30, B=[[0.138, 0.055, 0.0], [0.055, 0.165, 0.037], [0.037, 0.0, 0.119]], c=[3, 6, 12], g=[.45, .6, .8],
        m=[.00090, .00095, .00095], a=[.30, .42, .24], h=[16, 15, 17],
        C=dict(form="logou", sd=0.62, tau=3000), Dq=dict(form="semimarkov", sd=0.28, tau=2000),
        news=dict(rate=12 / DAY, size="gamma", shape=2.0, load=[3.5, 4.5, 3.5], profile="pareto", theta=50.0,
                  beta=2.4),
        burst=dict(p=.30, law="poisson", nu=1.5, delay="beta", ba=2.0, bb=3.0,
                   mix=_rows((.80, .10, .10), (.10, .80, .10), (.10, .10, .80)))),
    "dev/dataset_3": dict(
        seed=933, kappa=.70, B=[[0.091, 0.083, 0.0], [0.025, 0.058, 0.033], [0.058, 0.041, 0.107]], c=[5, 3.5, 11], g=[.6, .45, .75],
        m=[.00088, .00095, .00088], a=[.48, .48, .36], h=[14, 15, 16],
        C=dict(form="semimarkov", sd=0.58, tau=2000), Dq=dict(form="jump", sd=0.32, tau=1800),
        news=dict(rate=4 / DAY, size="exp", load=[12.0, 10.0, 14.0], profile="exp", theta=120.0),
        burst=dict(p=.35, law="unif", nx=5, delay="exp", scale=.6,
                   mix=_rows((.85, .10, .05), (.08, .84, .08), (.05, .10, .85)))),
    "hidden/dataset_1": dict(
        seed=9311, kappa=.45, B=[[0.167, 0.026, 0.044], [0.044, 0.15, 0.0], [0.026, 0.062, 0.123]], c=[3, 6, 4], g=[.5, .7, .6],
        m=[.00088, .00085, .00092], a=[.42, .30, .48], h=[15, 14, 16],
        C=dict(form="jump", sd=0.60, tau=2700), Dq=dict(form="jump", sd=0.30, tau=1800),
        news=dict(rate=8 / DAY, size="lognormal", sd=0.6, load=[6.0, 5.0, 7.5], profile="plateau", theta=90.0,
                  w=40.0, pw=0.3),
        burst=dict(p=.28, law="poisson", nu=1.8, delay="exp", scale=.5,
                   mix=_rows((.75, .15, .10), (.12, .75, .13), (.10, .15, .75)))),
    "hidden/dataset_2": dict(
        seed=9312, kappa=.70, B=[[0.198, 0.025, 0.0], [0.025, 0.165, 0.025], [0.0, 0.025, 0.182]], c=[2.5, 5, 12], g=[.42, .6, .85],
        m=[.00085, .00088, .00085], a=[.24, .36, .30], h=[17, 16, 15],
        C=dict(form="logou", sd=0.65, tau=3000), Dq=dict(form="logou", sd=0.30, tau=2400),
        news=dict(rate=10 / DAY, size="gamma", shape=1.5, load=[4.5, 4.0, 4.5], profile="exp", theta=45.0),
        burst=dict(p=.25, law="geom", nm=2.8, delay="unif",
                   mix=_rows((.80, .10, .10), (.10, .80, .10), (.12, .08, .80)))),
    "hidden/dataset_3": dict(
        seed=9313, kappa=.30, B=[[0.138, 0.064, 0.028], [0.073, 0.147, 0.018], [0.028, 0.028, 0.064]], c=[4, 3, 8], g=[.55, .45, .7],
        m=[.00080, .00072, .00100], a=[.48, .48, .36], h=[14, 15, 13],
        C=dict(form="semimarkov", sd=0.62, tau=1600), Dq=dict(form="logou", sd=0.28, tau=2400),
        news=dict(rate=5 / DAY, size="exp", load=[9.0, 9.0, 6.0], profile="pareto", theta=30.0, beta=1.8),
        burst=dict(p=.22, law="unif", nx=8, delay="beta", ba=3.0, bb=2.0,
                   mix=_rows((.65, .20, .15), (.15, .65, .20), (.20, .15, .65)))),
    "hidden/dataset_4": dict(
        seed=9314, kappa=.60, B=[[0.085, 0.0, 0.034], [0.034, 0.085, 0.0], [0.0, 0.034, 0.102]], c=[5, 3, 7], g=[.6, .5, .7],
        m=[.00125, .00118, .00128], a=[.36, .36, .36], h=[15, 15, 15],
        C=dict(form="jump", sd=0.60, tau=1500), Dq=dict(form="semimarkov", sd=0.32, tau=2000),
        news=dict(rate=14 / DAY, size="lognormal", sd=0.9, load=[3.0, 3.5, 3.0], profile="twoexp", theta=35.0,
                  theta2=240.0, pw=0.5),
        burst=dict(p=.38, law="poisson", nu=1.4, delay="exp", scale=.8,
                   mix=_rows((.85, .08, .07), (.07, .85, .08), (.08, .07, .85)))),
    "hidden/dataset_5": dict(
        seed=9315, kappa=.20, B=[[0.17, 0.057, 0.0], [0.057, 0.151, 0.057], [0.0, 0.094, 0.17]], c=[9, 2.5, 4], g=[.8, .45, .6],
        m=[.00082, .00078, .00078], a=[.18, .42, .51], h=[12, 18, 15],
        C=dict(form="logou", sd=0.65, tau=2000), Dq=dict(form="jump", sd=0.30, tau=3000),
        news=dict(rate=7 / DAY, size="gamma", shape=3.0, load=[5.0, 6.5, 5.5], profile="exp", theta=150.0),
        burst=dict(p=.25, law="geom", nm=3.2, delay="unif",
                   mix=_rows((.60, .25, .15), (.20, .60, .20), (.15, .25, .60)))),
    "hidden/dataset_6": dict(
        seed=9316, kappa=.80, B=[[0.056, 0.024, 0.024], [0.145, 0.056, 0.016], [0.145, 0.016, 0.056]], c=[2.2, 6, 16], g=[.45, .65, .88],
        m=[.00100, .00075, .00075], a=[.48, .48, .48], h=[16, 16, 16],
        C=dict(form="semimarkov", sd=0.63, tau=3600), Dq=dict(form="logou", sd=0.30, tau=2000),
        news=dict(rate=9 / DAY, size="lognormal", sd=1.1, load=[6.0, 4.0, 4.0], profile="plateau", theta=60.0,
                  w=90.0, pw=0.4),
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


def news_size(rng, nw, n):
    """Event sizes, mean 1."""
    if nw["size"] == "lognormal":
        s = nw["sd"]
        return np.exp(s * rng.normal(0.0, 1.0, n) - 0.5 * s * s)
    if nw["size"] == "gamma":
        k = nw["shape"]
        return rng.gamma(k, 1.0 / k, n)
    return rng.exponential(1.0, n)


def news_size_variance(nw):
    if nw["size"] == "lognormal":
        return float(np.exp(nw["sd"] ** 2) - 1.0)
    if nw["size"] == "gamma":
        return 1.0 / nw["shape"]
    return 1.0


def _texp(rng, th, n):
    zt = 1.0 - np.exp(-NCUT / th)
    return -th * np.log(1.0 - rng.uniform(0.0, 1.0, n) * zt)


def news_delay(rng, nw, n):
    """n delays from the response profile psi (non-increasing density on [0, NCUT])."""
    th = nw["theta"]
    if nw["profile"] == "exp":
        return _texp(rng, th, n)
    if nw["profile"] == "pareto":
        b = nw["beta"]
        zt = 1.0 - (1.0 + NCUT / th) ** (1.0 - b)
        return th * ((1.0 - rng.uniform(0.0, 1.0, n) * zt) ** (1.0 / (1.0 - b)) - 1.0)
    out = np.empty(n)
    first = rng.uniform(size=n) < nw["pw"]
    k = int(first.sum())
    if nw["profile"] == "plateau":
        out[first] = rng.uniform(0.0, nw["w"], k)
    else:
        out[first] = _texp(rng, th, k)
    out[~first] = _texp(rng, nw["theta2"] if nw["profile"] == "twoexp" else th, n - k)
    return out


def news_profile(nw, x):
    """The density psi at x (used for the stated facts)."""
    x = np.asarray(x, float)
    th = nw["theta"]

    def texp(t_):
        return np.exp(-x / t_) / (t_ * (1.0 - np.exp(-NCUT / t_)))
    if nw["profile"] == "exp":
        v = texp(th)
    elif nw["profile"] == "pareto":
        b = nw["beta"]
        zt = 1.0 - (1.0 + NCUT / th) ** (1.0 - b)
        v = (b - 1.0) / th * (1.0 + x / th) ** (-b) / zt
    elif nw["profile"] == "plateau":
        v = nw["pw"] * (x <= nw["w"]) / nw["w"] + (1.0 - nw["pw"]) * texp(th)
    else:
        v = nw["pw"] * texp(th) + (1.0 - nw["pw"]) * texp(nw["theta2"])
    return np.where((x >= 0) & (x <= NCUT), v, 0.0)


# ------------------------------------------------------------------------------------------------- simulation

# cause codes: 0 base primary, 1 leg of a base decision, 2 evoked primary, 3 leg of an evoked decision,
# 4 news-driven primary, 5 leg of a news-driven decision
def simulate(spec, rng, labels=None):
    B = np.asarray(spec["B"], float)
    bl = spec["burst"]; nw = spec["news"]
    tt, ii, cc, pp = [], [], [], []

    def execute(t0, i, code, parent=-1):
        """Record the primary trade of a decision at (t0, i) and draw its burst; returns the new trade indices."""
        new = []
        if t0 < T_END:
            tt.append(t0); ii.append(i); cc.append(code); pp.append(parent); new.append(len(tt) - 1)
        prim = len(tt) - 1
        if rng.uniform() < bl["p"]:
            n = size_draw(rng, bl)
            for k, d in zip(rng.choice(D, n, p=bl["mix"][i]), delay_draw(rng, bl, n)):
                if t0 + d < T_END:
                    tt.append(t0 + d); ii.append(int(k)); cc.append(code + 1); pp.append(prim)
                    new.append(len(tt) - 1)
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
    ne = rng.poisson(nw["rate"] * T_END)
    tau = np.sort(rng.uniform(0.0, T_END, ne))
    size = news_size(rng, nw, ne)
    for ke in range(ne):
        for i in range(D):
            for d in news_delay(rng, nw, rng.poisson(size[ke] * nw["load"][i])):
                if tau[ke] + d < T_END:
                    wave.extend(execute(tau[ke] + d, i, 4, ke))
    kap = float(spec["kappa"])
    while wave:
        nxt = []
        for k in wave:
            j, tk = ii[k], tt[k]
            p = np.searchsorted(tau, tk, side="right") - 1
            w = 1.0 + kap if (p >= 0 and tk - tau[p] <= NEWS_WINDOW) else 1.0
            for i in range(D):
                nc = rng.poisson(w * B[i, j])
                if nc == 0:
                    continue
                for d in lomax_draw(rng, spec["c"][j], spec["g"][j], nc):
                    if tk + d < T_END:
                        nxt.extend(execute(tk + d, i, 2, k))
        wave = nxt
    t = np.round(np.asarray(tt), 3); ins = np.asarray(ii, np.int64); cause = np.asarray(cc, np.int64)
    o = np.lexsort((ins, t))
    if labels is not None:            # development aid: true roles and parents (never shipped)
        inv = np.empty_like(o); inv[o] = np.arange(len(o))
        par = np.asarray(pp, np.int64)
        role = np.where(cause % 2 == 1, 1, np.where(cause == 0, 0, np.where(cause == 2, 2, 3)))
        parent = np.where((role == 1) | (role == 2), inv[np.maximum(par, 0)], par)
        labels.update(role=role[o], parent=parent[o], tau=tau, size=size)
    simulate.tau = tau
    return t[o], ins[o], cause[o], len(tau)


def branching_matrix(spec):
    """A = (I + M) B with M[i][k] = p E[n] mix[k][i] (instrument-i legs per decision on instrument k)."""
    bl = spec["burst"]
    m1 = size_moments(bl)[0]
    M = m1 * np.asarray(bl["mix"], float).T
    return (np.eye(D) + M) @ np.asarray(spec["B"], float)


def truth_record(spec, t, ins, cause, n_events, tau=None):
    A = branching_matrix(spec)
    mean_legs, var_legs = size_moments(spec["burst"])
    nw = spec["news"]
    return {
        "branching_matrix": A.round(12).tolist(),
        "spectral_radius": round(float(np.max(np.abs(np.linalg.eigvals(A)))), 12),   # 12 decimals: every LAPACK
        "endogenous_fraction": [float(np.isin(cause[ins == i], (2, 3)).mean()) for i in range(D)],
        "news_fraction": [float(np.isin(cause[ins == i], (4, 5)).mean()) for i in range(D)],
        "leg_share": [float(np.isin(cause[ins == i], (1, 3, 5)).mean()) for i in range(D)],
        "n_trades": int(len(t)), "n_by_instrument": np.bincount(ins, minlength=D).tolist(),
        "n_news_events": int(n_events), "news_size_variance": news_size_variance(nw),
        "news_boost": spec["kappa"], "boosted_share": (None if tau is None else float(np.mean(
            (np.searchsorted(tau, t, side="right") > 0)
            & (t - tau[np.maximum(np.searchsorted(tau, t, side="right") - 1, 0)] <= NEWS_WINDOW)))),
        "news_profile_max": float(news_profile(nw, np.array([0.0]))[0]),
        "legs_mean": mean_legs, "legs_variance": var_legs,
        "decision_matrix": spec["B"], "kernel": {"c": spec["c"], "gamma": spec["g"]},
        "common_factor": spec["C"], "instrument_factor": spec["Dq"], "news": nw, "burst": spec["burst"],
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


def run_one(name, out_dir, offset=0, spec=None, labels=False):
    """One specification with seed + 1000 * offset, written as a development-style folder with its truth."""
    spec = spec or SPECS[name]
    lab = {} if labels else None
    t, ins, cause, ne = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset), lab)
    out = Path(out_dir).resolve()
    write_dataset(out, t, ins)
    rec = truth_record(spec, t, ins, cause, ne, simulate.tau)
    rec["seed_offset"] = offset
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    if labels:
        np.savez(out / "labels.npz", **lab)
    return rec


def main(out_dir, dev_truth_path=None):
    out_dir = Path(out_dir).resolve()
    hidden, dev = {}, {}
    for name, spec in SPECS.items():
        t, ins, cause, ne = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        if kind == "dev":
            write_dataset(out_dir / "environment" / "data" / ds, t, ins)
            rec = dev[ds] = truth_record(spec, t, ins, cause, ne, simulate.tau)
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(out_dir / "tests" / "data" / ds, t, ins, prefix="hidden_")
            rec = hidden[ds] = truth_record(spec, t, ins, cause, ne, simulate.tau)
        print(f"{name:17s} n={rec['n_trades']:6d} events={ne:4d} rho={rec['spectral_radius']:.3f} "
              f"f={np.round(rec['endogenous_fraction'], 3)} news={np.round(rec['news_fraction'], 3)} "
              f"legs={np.round(rec['leg_share'], 3)}")
    with open(out_dir / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(hidden, indent=1))
    if dev_truth_path:
        with open(Path(dev_truth_path).resolve(), "w", newline="\n") as fh:
            fh.write(json.dumps(dev, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    dev_path = only = None; off = 0; labels = False
    if "--labels" in args:
        args.remove("--labels"); labels = True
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
        sys.exit("usage: python generate_data.py OUT [--dev-truth FILE] [--only NAME --seed-offset K [--labels]]")
    if only:
        print(json.dumps(run_one(only, args[0], off, labels=labels))[:400])
    else:
        main(args[0], dev_path)

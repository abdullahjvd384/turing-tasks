"""Synthetic trade records for common-shock-contagion (task 390027).

Each dataset: the trades of three instruments (labels 0, 1, 2) of one exchange that trades around the clock, a
continuous 30-day record, times in seconds from 00:00 of the first day, rounded to the millisecond.

Generative model
  Decisions. Every trade belongs to one trading decision. The decision's first trade is its PRIMARY trade; a
  decision executed as a burst has FOLLOW-ON trades after it. A decision is exogenous or evoked by one earlier
  trade, its parent.
    * Background decisions of instrument i (exogenous): primary trades from a Cox process with intensity
      m_i * L_i(t) * s_i(hour), the daily shape s_i(h) = 1 + amp_i cos(2 pi (h - peak_i) / 24) and a hidden activity
      level L_i (mean 1, log-normal marginal, exogenous, the three instruments independent with one law). Forms:
        jump        a fresh log-normal value at the events of a Poisson process (mean spacing tau)
        logou       exp of a stationary Ornstein-Uhlenbeck process (correlation time tau) on a 10-s grid
        semimarkov  gamma(3) regimes of mean length tau, a fresh log-normal value per regime
      The level starts three hours before the record (stationary at time 0).
    * Common shocks (exogenous, unobserved): the triggers (basket slices) of one dominant cross-pair rebalancer per
      dataset; trigger times on [-W, end), W = 5 s, form a Cox process whose rate alternates between the
      rebalancer's ACTIVE PERIODS (timer-driven, exponential durations of mean `on`, slices at random times with rate
      nu (on + off) / on) and IDLE periods (exponential durations of mean `off`, rate 0): mean rate nu, stationary
      start, independent of the levels and of the background decisions. Each trigger places one decision on each
      instrument of a random set S with |S| >= 2 (law pi over {0,1}, {0,2}, {1,2}, {0,1,2}); the decision on
      instrument i in S has its primary trade at trigger time + D_i, the D_i independent of each other and of S,
      D_i from an INSTRUMENT-SPECIFIC unimodal (or flat) lag law (exp truncated, unif or beta on a sub-window of
      [0, W]): a staggered per-pair schedule, each pair's order sent in its own time slot with independent jitter
      (polling, quote refresh, latency); the slot does not depend on which other pairs are in the slice, and the
      windows may overlap, so the order of two pairs can reverse. Shock decisions
      are exogenous decisions like the background ones (they may be bursts and their trades evoke decisions);
      decisions of a trigger falling outside the record are not recorded.
    * Bursts. With probability p a decision (any kind) is a burst: n >= 1 follow-on trades follow its primary trade
      at delays in [0.01, 2] s (true clock); n ~ 1 + Poisson(nu_b), geometric (mean nmean) or uniform on 1..nmax;
      each follow-on trade's instrument from row mix[i] (i = instrument of the primary trade); delays exp
      (truncated), unif or beta on the window. One law for every decision, at every time and level. Follow-on trades
      never start bursts.
    * Responses. Every trade of instrument j evokes Poisson(B[i][j]) decisions on instrument i; their primary
      trades follow the evoking trade at delays from the truncated Lomax density g_j(s) prop. to
      (1 + s / c_j)^-(1 + gamma_j) on [0, 600] s.
    * Causes. All trades of an evoked decision are endogenous (their parent is the decision's parent); all trades
      of an exogenous decision (background or shock) are exogenous.
  Simulation is in the cluster representation, so every trade carries its cause and kind. Trades after the end of
  the record are dropped; nothing exists before time 0 (except shock times in [-W, 0)).

Ground truth (known by construction, nothing fitted)
  response_matrix = B (generating parameter);
  reflexivity R = spectral radius of K = B (I + C), the decision-level next-generation matrix (K[i][j] = expected
  number of instrument-i decisions evoked by the trades of one decision whose primary trade is on j),
  C[k][j] = p E[n] mix[j][k] = expected number of follow-on trades on instrument k of such a decision;
  endogenous_fraction = realised share of endogenous trades among the recorded trades of each instrument;
  shock_fraction = realised share of trades of shock-triggered decisions among the recorded trades of each
  instrument.
  Diagnostics (not graded): expected trade counts, realised shock counts, shock-decision shares.

usage:
  python generate_data.py <out_dir> [--dev-truth FILE]
      writes <out_dir>/environment/data/dataset_{1,2,3}/, <out_dir>/tests/data/hidden_{1..6}/ and
      <out_dir>/tests/data/ground_truth.json (all files byte-identical with numpy 1.26.4)
  python generate_data.py <out_dir> --only NAME --seed-offset K
      one specification (e.g. hidden/dataset_2) with seed + 1000 K, written as a plain folder with truth.json
"""
import json
import sys
from pathlib import Path

import numpy as np

NI = 3                      # instruments
DAY_S = 86400.0
RECORD_S = 30 * DAY_S
DELAY_MAX = 600.0           # support of the reaction-delay density (s)
FOLLOW_LO, FOLLOW_HI = 0.01, 2.0
SHOCK_W = 5.0               # window of the decisions of one common shock (s)
WARMUP_S = 3 * 3600.0
SUBSETS = ((0, 1), (0, 2), (1, 2), (0, 1, 2))


def leg_matrix(stay):
    """Follow-on instrument distribution per primary instrument: stay on the primary's instrument with
    probability `stay`, otherwise one of the other two with equal probability."""
    off = (1.0 - stay) / 2.0
    return [[stay if a == b else off for b in range(NI)] for a in range(NI)]


# B: responses (rows: instrument of the evoked decision, columns: instrument of the evoking trade); c, g: Lomax scale
# (s) and tail exponent per evoking instrument; m: background decision rate (per s); amp, peak: daily shape; level:
# form, sd (log-sd), tau (s); burst: burst law; shock: mean trigger rate nu (per s), subset law pi over SUBSETS, lag:
# instrument -> (law, parameters, lo, hi) on [lo, hi] s, on / off: mean session / pause durations (s).
SPECS = {
    "dev/dataset_1": dict(seed=3901, B=[[0.260, 0.060, 0.000], [0.050, 0.220, 0.040], [0.000, 0.090, 0.240]], c=[4, 9, 6],
                          g=[.5, .7, .6], m=[0.000547, 0.000515, 0.000547], amp=[.6, .4, .7], peak=[15, 16, 14],
                          level=dict(form="jump", sd=.65, tau=1800),
                          burst=dict(p=.25, law="poisson", nu=2.0, mix=leg_matrix(.8), delay="exp", scale=.6),
                          shock=dict(nu=0.000707, pi=[.3, .2, .2, .3],
                                        lag={0: ("unif", {}, 0.0, 1.0), 1: ("exp", {"scale": 0.5}, 1.5, 3.0), 2: ("beta", {"a": 3.0, "b": 2.0}, 3.0, 5.0)}, on=500.0, off=3500.0)),
    "dev/dataset_2": dict(seed=3902, B=[[0.286, 0.038, 0.038], [0.029, 0.267, 0.057], [0.057, 0.029, 0.248]], c=[3, 7, 14],
                          g=[.4, .6, .8], m=[0.000666, 0.000703, 0.000666], amp=[.5, .7, .4], peak=[16, 15, 17],
                          level=dict(form="logou", sd=.6, tau=2400),
                          burst=dict(p=.20, law="geom", nmean=3.0, mix=leg_matrix(.7), delay="unif"),
                          shock=dict(nu=0.000666, pi=[.25, .25, .25, .25],
                                        lag={2: ("exp", {"scale": 0.3}, 0.0, 1.2), 0: ("beta", {"a": 2.0, "b": 2.0}, 1.0, 3.0), 1: ("unif", {}, 2.5, 5.0)}, on=240.0, off=2800.0)),
    "dev/dataset_3": dict(seed=3903, B=[[0.177, 0.118, 0.000], [0.049, 0.138, 0.049], [0.099, 0.059, 0.217]], c=[5, 3.5, 11],
                          g=[.6, .45, .75], m=[0.000528, 0.000557, 0.000469], amp=[.9, .9, .7], peak=[14, 15, 16],
                          level=dict(form="semimarkov", sd=.7, tau=2000),
                          burst=dict(p=.30, law="fixed", nmax=5, mix=leg_matrix(.85), delay="beta", a=2.0, b=3.0),
                          shock=dict(nu=0.000586, pi=[.4, .15, .15, .3],
                                        lag={1: ("beta", {"a": 2.0, "b": 3.0}, 0.0, 1.5), 2: ("unif", {}, 1.2, 2.6), 0: ("exp", {"scale": 0.6}, 2.6, 5.0)}, on=330.0, off=3300.0)),
    "hidden/dataset_1": dict(seed=39101, B=[[0.236, 0.049, 0.069], [0.069, 0.216, 0.000], [0.029, 0.098, 0.196]], c=[3, 6, 4],
                             g=[.5, .7, .6], m=[0.000511, 0.000511, 0.000541], amp=[.7, .5, .8], peak=[15, 14, 16],
                             level=dict(form="jump", sd=.72, tau=2700),
                             burst=dict(p=.25, law="poisson", nu=2.0, mix=leg_matrix(.75), delay="exp", scale=.5),
                             shock=dict(nu=0.000722, pi=[.3, .2, .2, .3],
                                        lag={0: ("unif", {}, 0.0, 1.0), 1: ("exp", {"scale": 0.5}, 1.5, 3.0), 2: ("beta", {"a": 3.0, "b": 2.0}, 3.0, 5.0)}, on=240.0, off=3000.0)),
    "hidden/dataset_2": dict(seed=39102, B=[[0.326, 0.029, 0.000], [0.029, 0.288, 0.029], [0.000, 0.029, 0.307]], c=[2.5, 5, 12],
                             g=[.42, .6, .85], m=[0.000656, 0.000721, 0.000656], amp=[.4, .6, .5], peak=[17, 16, 15],
                             level=dict(form="logou", sd=.75, tau=3000),
                             burst=dict(p=.22, law="geom", nmean=2.8, mix=leg_matrix(.8), delay="unif"),
                             shock=dict(nu=0.000656, pi=[.25, .25, .25, .25],
                                        lag={2: ("exp", {"scale": 0.3}, 0.0, 1.2), 0: ("beta", {"a": 2.0, "b": 2.0}, 1.0, 3.0), 1: ("unif", {}, 2.5, 5.0)}, on=450.0, off=4000.0)),
    "hidden/dataset_3": dict(seed=39103, B=[[0.200, 0.100, 0.000], [0.120, 0.200, 0.000], [0.030, 0.030, 0.160]], c=[4, 3, 8],
                             g=[.55, .45, .7], m=[0.000552, 0.000483, 0.000759], amp=[.9, .8, .6], peak=[14, 15, 13],
                             level=dict(form="semimarkov", sd=.75, tau=1600),
                             burst=dict(p=.20, law="fixed", nmax=6, mix=leg_matrix(.6), delay="beta", a=3.0, b=2.0),
                             shock=dict(nu=0.000897, pi=[.5, .1, .1, .3],
                                        lag={1: ("unif", {}, 0.0, 1.2), 2: ("beta", {"a": 2.0, "b": 2.0}, 1.2, 3.2), 0: ("exp", {"scale": 0.5}, 3.0, 5.0)}, on=250.0, off=2750.0)),
    "hidden/dataset_4": dict(seed=39104, B=[[0.140, 0.030, 0.050], [0.050, 0.140, 0.000], [0.000, 0.050, 0.160]], c=[5, 3, 7],
                             g=[.6, .5, .7], m=[0.000593, 0.000593, 0.000593], amp=[.6, .6, .6], peak=[15, 15, 15],
                             level=dict(form="jump", sd=.72, tau=1500),
                             burst=dict(p=.35, law="poisson", nu=1.5, mix=leg_matrix(.85), delay="exp", scale=.8),
                             shock=dict(nu=0.000949, pi=[.15, .15, .15, .55],
                                        lag={0: ("beta", {"a": 2.0, "b": 3.0}, 0.0, 1.5), 2: ("exp", {"scale": 0.4}, 1.2, 2.8), 1: ("beta", {"a": 3.0, "b": 2.0}, 2.8, 5.0)}, on=240.0, off=3000.0)),
    "hidden/dataset_5": dict(seed=39105, B=[[0.240, 0.080, 0.000], [0.080, 0.180, 0.080], [0.000, 0.120, 0.240]], c=[9, 2.5, 4],
                             g=[.8, .45, .6], m=[0.000746, 0.000671, 0.000746], amp=[.3, .7, .9], peak=[12, 18, 15],
                             level=dict(form="logou", sd=.75, tau=2400),
                             burst=dict(p=.20, law="geom", nmean=3.2, mix=leg_matrix(.6), delay="unif"),
                             shock=dict(nu=0.000597, pi=[.2, .4, .2, .2],
                                        lag={2: ("unif", {}, 0.0, 1.0), 1: ("exp", {"scale": 0.6}, 1.0, 3.0), 0: ("unif", {}, 3.0, 5.0)}, on=400.0, off=4000.0)),
    "hidden/dataset_6": dict(seed=39106, B=[[0.263, 0.019, 0.000], [0.094, 0.207, 0.019], [0.047, 0.094, 0.188]], c=[2.2, 6, 16],
                             g=[.45, .65, .88], m=[0.000627, 0.000456, 0.000399], amp=[.8, .8, .8], peak=[16, 16, 16],
                             level=dict(form="semimarkov", sd=.75, tau=3600),
                             burst=dict(p=.25, law="fixed", nmax=6, mix=leg_matrix(.8), delay="exp", scale=.4),
                             shock=dict(nu=0.000627, pi=[.35, .1, .35, .2],
                                        lag={1: ("exp", {"scale": 0.3}, 0.0, 1.0), 0: ("unif", {}, 1.5, 3.0), 2: ("beta", {"a": 2.0, "b": 2.0}, 3.0, 5.0)}, on=400.0, off=3600.0)),
}


def lomax_delay(rng, c, g, n):
    """n draws from the truncated Lomax density on [0, DELAY_MAX] by inversion."""
    z = 1.0 - (1.0 + DELAY_MAX / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def activity_level(rng, lev):
    """Piecewise-constant level on [0, RECORD_S): (change times starting at 0, values), mean 1."""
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
    """E[n | burst]."""
    if law["law"] == "poisson":
        return 1.0 + law["nu"]
    if law["law"] == "geom":
        return float(law["nmean"])
    return (1.0 + law["nmax"]) / 2.0


def followon_var(law):
    """Var of the number of follow-on trades of a decision (0 for a decision that is not a burst)."""
    p, m1 = law["p"], followon_mean(law)
    if law["law"] == "poisson":
        v = law["nu"]
    elif law["law"] == "geom":
        q = 1.0 / law["nmean"]
        v = (1.0 - q) / q ** 2
    else:
        v = (law["nmax"] ** 2 - 1.0) / 12.0
    return p * (v + m1 * m1) - (p * m1) ** 2


def window_draw(rng, kind, law, lo, hi, n):
    """n delays on [lo, hi]: kind exp (truncated, law['scale']), unif or beta(law['a'], law['b'])."""
    span = hi - lo
    if kind == "exp":
        s = law["scale"]
        x = -s * np.log(1.0 - rng.uniform(0.0, 1.0, n) * (1.0 - np.exp(-span / s)))
    elif kind == "unif":
        x = rng.uniform(0.0, span, n)
    else:
        x = span * rng.beta(law["a"], law["b"], n)
    return lo + x


def trigger_times(rng, sh):
    """Trigger times on [-W, end): a Cox process whose rate alternates between sessions (exponential durations of mean
    on, rate nu (on + off) / on) and pauses (exponential durations of mean off, rate 0); mean rate nu, stationary start."""
    t0, t1 = -SHOCK_W, RECORD_S
    on, off = sh["on"], sh["off"]
    rate = sh["nu"] * (on + off) / on
    active = rng.uniform() < on / (on + off)
    t = t0
    out = []
    while t < t1:
        d = rng.exponential(on if active else off)
        if active:
            b = min(t + d, t1)
            out.append(rng.uniform(t, b, rng.poisson(rate * (b - t))))
        t += d
        active = not active
    return np.sort(np.concatenate(out)) if out else np.zeros(0)


def simulate(spec, rng):
    """Returns time, instrument, endo (0/1), kind (0 background, 1 shock, 2 evoked) per trade, sorted by recorded
    time, and the number of shocks with at least two recorded decisions."""
    B = np.asarray(spec["B"], float)
    law, sh = spec["burst"], spec["shock"]
    tt, ii, endo, kind = [], [], [], []

    def execute(t0, i, cause, k):
        """Record one decision: its primary trade at t0 and, for a burst, its follow-on trades."""
        tt.append(t0); ii.append(i); endo.append(cause); kind.append(k)
        if rng.uniform() < law["p"]:
            n = followon_count(rng, law)
            legs = rng.choice(NI, n, p=law["mix"][i])
            for leg, dl in zip(legs, window_draw(rng, law["delay"], law, FOLLOW_LO, FOLLOW_HI, n)):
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
    nshock = 0
    for tau in trigger_times(rng, sh):
        S = SUBSETS[rng.choice(len(SUBSETS), p=sh["pi"])]
        rec = 0
        for i in S:
            kind_, law_, lo_, hi_ = sh["lag"][i]
            d = window_draw(rng, kind_, law_, lo_, hi_, 1)[0]
            if 0.0 <= tau + d < RECORD_S:
                execute(tau + d, i, 0, 1); rec += 1
        nshock += rec >= 2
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
    order = np.lexsort((inst, t))
    return t[order], inst[order], endo[order], kind[order], nshock


def followon_composition(spec):
    """C[k][j]: expected number of follow-on trades on instrument k of a decision whose primary trade is on j."""
    law = spec["burst"]
    return law["p"] * followon_mean(law) * np.asarray(law["mix"], float).T


def next_generation(spec):
    return np.asarray(spec["B"], float) @ (np.eye(NI) + followon_composition(spec))


def radius(M):
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def expected_counts(spec):
    """Expected decisions and trades per instrument over the record (stationary approximation)."""
    sh = spec["shock"]
    member = np.array([sum(p for S, p in zip(SUBSETS, sh["pi"]) if i in S) for i in range(NI)])
    exo = (np.asarray(spec["m"], float) + sh["nu"] * member) * RECORD_S
    K = next_generation(spec)
    dec = np.linalg.solve(np.eye(NI) - K, exo)
    trades = (np.eye(NI) + followon_composition(spec)) @ dec
    shock_trades = (np.eye(NI) + followon_composition(spec)) @ (sh["nu"] * member * RECORD_S)
    return dec, trades, shock_trades


def truth_record(spec, t, inst, endo, kind, nshock):
    B = np.asarray(spec["B"], float)
    C = followon_composition(spec)
    K = B @ (np.eye(NI) + C)
    dec, trades, _ = expected_counts(spec)
    return {
        "response_matrix": B.tolist(),
        "reflexivity": round(radius(K), 12),          # 12 decimals: identical on every LAPACK
        "endogenous_fraction": [float(endo[inst == i].mean()) for i in range(NI)],
        "shock_fraction": [float((kind[inst == i] == 1).mean()) for i in range(NI)],
        "next_generation_matrix": K.round(12).tolist(),
        "followon_composition": C.round(12).tolist(),
        "followon_count_variance": round(followon_var(spec["burst"]), 6),
        "expected_trades": [round(float(x), 1) for x in trades],
        "n_shocks_recorded": int(nshock),
        "n_trades": int(len(t)), "n_by_instrument": np.bincount(inst, minlength=NI).tolist(),
        "kernel": {"c": spec["c"], "gamma": spec["g"]}, "level": spec["level"], "burst": spec["burst"],
        "shock": spec["shock"], "base_rate": spec["m"], "amp": spec["amp"], "peak": spec["peak"],
        "seed": spec["seed"],
    }


def write_record(folder, t, inst, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        fh.write(f"{0.0:.3f},{RECORD_S:.3f}\n")
    with open(folder / f"{prefix}trades.csv", "w", newline="\n") as fh:
        fh.write("time,instrument\n")
        fh.write("".join(f"{a:.3f},{b}\n" for a, b in zip(t, inst)))


def one_spec(name, out_dir, offset=0):
    spec = SPECS[name]
    sim = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out_dir)
    write_record(out, sim[0], sim[1])
    rec = truth_record(spec, *sim)
    rec["seed_offset"] = offset
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    return rec


def main(out_dir, dev_truth_path=None):
    out_dir = Path(out_dir)
    hidden, dev = {}, {}
    for name, spec in SPECS.items():
        sim = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        if kind == "dev":
            write_record(out_dir / "environment" / "data" / ds, sim[0], sim[1])
            rec = dev[ds] = truth_record(spec, *sim)
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_record(out_dir / "tests" / "data" / ds, sim[0], sim[1], prefix="hidden_")
            rec = hidden[ds] = truth_record(spec, *sim)
        print(f"{name:18s} trades={rec['n_trades']:6d} R={rec['reflexivity']:.3f} "
              f"f={np.round(rec['endogenous_fraction'], 3)} s={np.round(rec['shock_fraction'], 3)}")
    with open(out_dir / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(hidden, indent=1))
    if dev_truth_path:
        with open(dev_truth_path, "w", newline="\n") as fh:
            fh.write(json.dumps(dev, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--expected":
        for name, spec in SPECS.items():
            dec, trades, st = expected_counts(spec)
            print(f"{name:18s} trades={trades.sum():7.0f} R={radius(next_generation(spec)):.3f} "
                  f"shock_share={np.round(st / trades, 3)} per-inst={np.round(trades)}")
        sys.exit(0)
    opts = {}
    for flag in ("--dev-truth", "--only", "--seed-offset"):
        if flag in args:
            k = args.index(flag)
            opts[flag] = args[k + 1]
            del args[k:k + 2]
    if len(args) != 1:
        sys.exit("usage: python generate_data.py <out_dir> [--dev-truth FILE] [--only NAME --seed-offset K]")
    if "--only" in opts:
        print(json.dumps(one_spec(opts["--only"], args[0], int(opts.get("--seed-offset", 0))))[:300])
    else:
        main(args[0], opts.get("--dev-truth"))

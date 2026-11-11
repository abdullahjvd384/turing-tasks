"""Synthetic trade records for signed-flow-reflexivity (task 404404).

Each dataset: the trades of three instruments (labels 0, 1, 2) of one venue that trades around the clock, a
continuous 30-day record, times in seconds from 00:00 of the first day, rounded to the millisecond, and the side
(buy / sell) of every trade AS INFERRED by a trade-classification rule.

Generative model
  Decisions. Every trade belongs to one trading decision, which buys or sells; all its trades have its side. The
  decision's first trade is its PRIMARY trade; a decision executed as a burst has FOLLOW-ON trades after it. A
  decision is exogenous or evoked by one earlier trade, its parent.
    * Exogenous decisions of instrument i: primary trades from a Cox process with intensity m_i * L_i(t) * s_i(hour),
      the daily shape s_i(h) = 1 + amp_i cos(2 pi (h - peak_i) / 24) and a hidden activity level L_i (mean 1,
      log-normal marginal, exogenous, the three instruments independent with one law). Forms:
        jump        a fresh log-normal value at the events of a Poisson process (mean spacing tau)
        logou       exp of a stationary Ornstein-Uhlenbeck process (correlation time tau) on a 10-s grid
        semimarkov  gamma(3) regimes of mean length tau, a fresh log-normal value per regime
      The level starts three hours before the record (stationary at time 0). The side of an exogenous decision is
      buy or sell with probability 1/2, independently of everything else.
    * Bursts. With probability p a decision (any kind) is a burst: n >= 1 follow-on trades follow its primary trade
      at delays in [0.01, 2] s (true clock); n ~ 1 + Poisson(nu_b), geometric (mean nmean) or uniform on 1..nmax;
      each follow-on trade's instrument from row mix[i] (i = instrument of the primary trade: the primary's
      instrument with probability `stay`, otherwise either other instrument with equal probability); delays exp
      (truncated), unif or beta on the window. One law for every decision, at every time and level, whatever its
      cause or side. Follow-on trades never start bursts.
    * Responses. A trade of instrument j with side s evokes Poisson(S[i][j]) decisions on instrument i with side s
      (same side) and Poisson(O[i][j]) decisions with the opposite side; their primary trades follow the evoking
      trade at delays from truncated Lomax densities (1 + d / c)^-(1 + gamma) on [0, 600] s, with (cS_j, gS_j) for
      the same-side and (cO_j, gO_j) for the opposite-side responses.
    * Causes. All trades of an evoked decision are endogenous (their parent is the decision's parent); all trades
      of an exogenous decision are exogenous.
  Recorded side. A data vendor classifies every trade by the quote rule against its latest snapshot of the
  instrument's book; snapshots of all three books are polled together every POLL_S = 2 s. Every trade is
  mislabelled with probability eps[instrument]; two consecutive trades of one instrument in the same 2-s frame have
  LINKED errors with probability kap (same true side: the same error status; opposite true sides: never both
  wrong), see classification_errors; otherwise errors are independent of each other and of everything else.
  Simulation is in the cluster representation, so every trade carries its cause and side. Trades after the end of
  the record are dropped; nothing exists before time 0.

Ground truth (known by construction, nothing fitted)
  same_side_response = S, opposite_side_response = O (generating parameters);
  imbalance_reflexivity = spectral radius of (S - O)(I + C), C[k][j] = p E[n] mix[j][k] = expected number of
  follow-on trades on instrument k of a decision whose primary trade is on j (decision-level next-generation
  matrix of the signed flow: the expected net number of same-minus-opposite side decisions);
  endogenous_fraction = realised share of endogenous trades among the recorded trades of each instrument.
  Diagnostics (not graded): reflexivity rho((S + O)(I + C)), realised misclassification shares, expected counts.

usage:
  python generate_data.py <out_dir> [--dev-truth FILE]
      writes <out_dir>/environment/data/dataset_{1,2,3}/, <out_dir>/tests/data/hidden_{1..6}/ and
      <out_dir>/tests/data/ground_truth.json (all files byte-identical with numpy 1.26.4)
  python generate_data.py <out_dir> --only NAME --seed-offset K
      one specification (e.g. hidden/dataset_2) with seed + 1000 K, written as a plain folder with truth.json
  python generate_data.py --expected
"""
import json
import sys
from pathlib import Path

import numpy as np

NI = 3                      # instruments
DAY_S = 86400.0
RECORD_S = 30 * DAY_S
DELAY_MAX = 600.0           # support of the reaction-delay densities (s)
FOLLOW_LO, FOLLOW_HI = 0.01, 2.0
POLL_S = 2.0               # book-snapshot interval of the side classification (s)
WARMUP_S = 3 * 3600.0


def leg_matrix(stay):
    """Follow-on instrument distribution per primary instrument: stay on the primary's instrument with
    probability `stay`, otherwise one of the other two with equal probability."""
    off = (1.0 - stay) / 2.0
    return [[stay if a == b else off for b in range(NI)] for a in range(NI)]


# S, O: same-side / opposite-side responses (rows: instrument of the evoked decision, columns: instrument of the
# evoking trade); cS, gS / cO, gO: Lomax scale (s) and tail exponent per evoking instrument for same-side /
# opposite-side responses; eps: misclassification probability per instrument; m: exogenous decision rate (per s);
# amp, peak: daily shape; level: form, sd (log-sd), tau (s); burst: burst law.
SPECS = {
    "dev/dataset_1": dict(seed=4041, S=[[0.220, 0.050, 0.000], [0.040, 0.180, 0.030], [0.000, 0.070, 0.200]],
                          O=[[0.070, 0.010, 0.010], [0.010, 0.060, 0.010], [0.010, 0.020, 0.060]],
                          eps=[0.12, 0.18, 0.15], kap=0.70, cS=[8, 12, 10], gS=[.5, .6, .55], cO=[2, 2.5, 2.2], gO=[.85, .8, .9],
                          m=[0.00137, 0.00125, 0.00137], amp=[0.6, 0.4, 0.7], peak=[15, 16, 14],
                          level=dict(form="jump", sd=.65, tau=1800),
                          burst=dict(p=.25, law="poisson", nu=1.0, mix=leg_matrix(0.5), delay="exp", scale=.6)),
    "dev/dataset_2": dict(seed=4042, S=[[0.180, 0.030, 0.030], [0.020, 0.200, 0.040], [0.040, 0.020, 0.170]],
                          O=[[0.090, 0.010, 0.010], [0.010, 0.070, 0.020], [0.020, 0.010, 0.080]],
                          eps=[0.20, 0.10, 0.14], kap=0.55, cS=[6, 15, 9], gS=[.45, .6, .5], cO=[2.5, 2, 3], gO=[.9, .75, .85],
                          m=[0.00152, 0.00166, 0.00152], amp=[0.5, 0.7, 0.4], peak=[16, 15, 17],
                          level=dict(form="logou", sd=.6, tau=2400),
                          burst=dict(p=.20, law="geom", nmean=2.0, mix=leg_matrix(0.4), delay="beta", a=4.0, b=1.5)),
    "dev/dataset_3": dict(seed=4043, S=[[0.150, 0.090, 0.000], [0.040, 0.120, 0.040], [0.080, 0.040, 0.180]],
                          O=[[0.050, 0.020, 0.000], [0.010, 0.050, 0.010], [0.010, 0.010, 0.040]],
                          eps=[0.11, 0.15, 0.20], kap=0.85, cS=[5, 4, 9], gS=[.6, .45, .7], cO=[3, 6, 4], gO=[.7, .6, .8],
                          m=[0.00134, 0.00147, 0.00121], amp=[0.7, 0.7, 0.6], peak=[14, 15, 16],
                          level=dict(form="semimarkov", sd=.7, tau=2000),
                          burst=dict(p=.30, law="fixed", nmax=3, mix=leg_matrix(0.6), delay="exp", scale=.3)),
    "hidden/dataset_1": dict(seed=40401, S=[[0.200, 0.040, 0.020], [0.050, 0.160, 0.000], [0.020, 0.060, 0.190]],
                             O=[[0.100, 0.020, 0.000], [0.020, 0.080, 0.010], [0.000, 0.020, 0.090]],
                             eps=[0.16, 0.16, 0.10], kap=0.80, cS=[10, 8, 14], gS=[.4, .5, .45], cO=[2, 2, 2.5], gO=[.9, .85, .9],
                             m=[0.001414, 0.001414, 0.001414], amp=[0.7, 0.5, 0.65], peak=[15, 14, 16],
                             level=dict(form="jump", sd=.72, tau=1500),
                             burst=dict(p=.25, law="poisson", nu=0.8, mix=leg_matrix(0.45), delay="unif")),
    "hidden/dataset_2": dict(seed=40402, S=[[0.240, 0.030, 0.000], [0.030, 0.210, 0.030], [0.000, 0.030, 0.220]],
                             O=[[0.060, 0.000, 0.020], [0.010, 0.050, 0.000], [0.010, 0.010, 0.070]],
                             eps=[0.10, 0.12, 0.22], kap=0.60, cS=[12, 6, 16], gS=[.5, .65, .4], cO=[2.2, 3, 2], gO=[.8, .7, .9],
                             m=[0.001429, 0.001429, 0.001429], amp=[0.4, 0.6, 0.5], peak=[17, 16, 15],
                             level=dict(form="logou", sd=.75, tau=3000),
                             burst=dict(p=.22, law="geom", nmean=2.2, mix=leg_matrix(0.55), delay="beta", a=3.0, b=1.2)),
    "hidden/dataset_3": dict(seed=40403, S=[[0.170, 0.080, 0.000], [0.070, 0.170, 0.000], [0.030, 0.030, 0.140]],
                             O=[[0.080, 0.020, 0.010], [0.020, 0.070, 0.010], [0.010, 0.000, 0.050]],
                             eps=[0.18, 0.11, 0.13], kap=0.90, cS=[5, 4, 7], gS=[.6, .55, .7], cO=[4, 6, 3], gO=[.7, .6, .75],
                             m=[0.001240, 0.001240, 0.001240], amp=[0.7, 0.65, 0.6], peak=[14, 15, 13],
                             level=dict(form="semimarkov", sd=.75, tau=1600),
                             burst=dict(p=.25, law="fixed", nmax=4, mix=leg_matrix(0.35), delay="beta", a=2.0, b=2.0)),
    "hidden/dataset_4": dict(seed=40404, S=[[0.140, 0.030, 0.050], [0.050, 0.130, 0.000], [0.000, 0.050, 0.150]],
                             O=[[0.110, 0.010, 0.020], [0.010, 0.090, 0.010], [0.010, 0.020, 0.100]],
                             eps=[0.10, 0.20, 0.15], kap=0.50, cS=[9, 9, 9], gS=[.5, .5, .5], cO=[2.5, 2.5, 2.5], gO=[.85, .85, .85],
                             m=[0.001182, 0.001182, 0.001182], amp=[0.6, 0.6, 0.6], peak=[15, 15, 15],
                             level=dict(form="jump", sd=.72, tau=2700),
                             burst=dict(p=.30, law="poisson", nu=1.2, mix=leg_matrix(0.6), delay="exp", scale=.4)),
    "hidden/dataset_5": dict(seed=40405, S=[[0.210, 0.070, 0.000], [0.070, 0.160, 0.060], [0.000, 0.090, 0.210]],
                             O=[[0.050, 0.020, 0.000], [0.010, 0.040, 0.020], [0.000, 0.020, 0.060]],
                             eps=[0.14, 0.22, 0.12], kap=0.75, cS=[15, 4, 8], gS=[.4, .6, .5], cO=[2, 2.5, 3.5], gO=[.9, .8, .65],
                             m=[0.001593, 0.001593, 0.001593], amp=[0.3, 0.6, 0.7], peak=[12, 18, 15],
                             level=dict(form="logou", sd=.75, tau=2400),
                             burst=dict(p=.20, law="geom", nmean=1.8, mix=leg_matrix(0.4), delay="unif")),
    "hidden/dataset_6": dict(seed=40406, S=[[0.220, 0.020, 0.000], [0.080, 0.180, 0.020], [0.040, 0.080, 0.170]],
                             O=[[0.080, 0.010, 0.010], [0.030, 0.070, 0.000], [0.010, 0.030, 0.080]],
                             eps=[0.12, 0.10, 0.19], kap=0.65, cS=[6, 11, 13], gS=[.55, .45, .5], cO=[2, 3, 2], gO=[.85, .75, .9],
                             m=[0.001042, 0.001042, 0.001042], amp=[0.7, 0.7, 0.7], peak=[16, 16, 16],
                             level=dict(form="semimarkov", sd=.75, tau=3600),
                             burst=dict(p=.25, law="fixed", nmax=4, mix=leg_matrix(0.5), delay="exp", scale=.5)),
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


def simulate(spec, rng):
    """Returns time, instrument, recorded side (+1 buy, -1 sell), endo (0/1), true side, flipped (0/1) per trade,
    sorted by recorded time (ties by instrument)."""
    S = np.asarray(spec["S"], float); O = np.asarray(spec["O"], float)
    law = spec["burst"]
    tt, ii, endo, side = [], [], [], []

    def execute(t0, i, cause, sg):
        """Record one decision with side sg: its primary trade at t0 and, for a burst, its follow-on trades."""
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
                for rate, sg, cc, gg in ((S[i, j], sk, spec["cS"][j], spec["gS"][j]),
                                         (O[i, j], -sk, spec["cO"][j], spec["gO"][j])):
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
    order = np.lexsort((inst, t))
    t, inst, endo, side = t[order], inst[order], endo[order], side[order]
    flip = classification_errors(rng, t, inst, side, spec["eps"], spec["kap"])
    obs = np.where(flip, -side, side)
    return t, inst, obs, endo, side, flip


def classification_errors(rng, t, inst, side, eps, kap):
    """Error indicators of the recorded sides (record order: time, then instrument). The vendor polls the books of
    all three instruments every POLL_S seconds (snapshots at 0, POLL_S, 2 POLL_S, ... on the recorded clock) and
    classifies each trade against the latest snapshot of its instrument. Per instrument, take its trades in record
    order: a trade with no earlier trade of its instrument in the same frame [k POLL_S, (k + 1) POLL_S) is wrong
    with probability eps[i]; otherwise, with probability kap its error is LINKED to that previous trade's (the same
    stale snapshot): same true side -> the same error status; opposite true side -> wrong only if the previous trade
    was correct, then with probability eps / (1 - eps) (errors of opposite sides exclude each other); with
    probability 1 - kap it is wrong with probability eps[i] afresh. Every trade is wrong with probability eps[i].
    Independent across instruments and frames, and of everything else."""
    n = len(t)
    u_link = rng.uniform(0.0, 1.0, n); u_err = rng.uniform(0.0, 1.0, n)
    eps = np.asarray(eps, float)
    flip = np.zeros(n, bool)
    frame = np.floor(t / POLL_S).astype(np.int64)
    last = [-1] * NI
    for k in range(n):
        i = inst[k]; p = last[i]
        e_i = eps[i]
        if p >= 0 and frame[p] == frame[k] and u_link[k] < kap:
            if side[p] == side[k]:
                flip[k] = flip[p]
            else:
                flip[k] = (not flip[p]) and u_err[k] < e_i / (1.0 - e_i)
        else:
            flip[k] = u_err[k] < e_i
        last[i] = k
    return flip


def followon_composition(spec):
    """C[k][j]: expected number of follow-on trades on instrument k of a decision whose primary trade is on j."""
    law = spec["burst"]
    return law["p"] * followon_mean(law) * np.asarray(law["mix"], float).T


def radius(M):
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def signed_matrices(spec):
    S = np.asarray(spec["S"], float); O = np.asarray(spec["O"], float)
    IC = np.eye(NI) + followon_composition(spec)
    return (S + O) @ IC, (S - O) @ IC


def expected_counts(spec):
    """Expected decisions and trades per instrument over the record (stationary approximation)."""
    K, _ = signed_matrices(spec)
    dec = np.linalg.solve(np.eye(NI) - K, np.asarray(spec["m"], float) * RECORD_S)
    trades = (np.eye(NI) + followon_composition(spec)) @ dec
    return dec, trades


def truth_record(spec, t, inst, obs, endo, side, flip):
    K, Kimb = signed_matrices(spec)
    C = followon_composition(spec)
    _, trades = expected_counts(spec)
    return {
        "same_side_response": np.asarray(spec["S"], float).tolist(),
        "opposite_side_response": np.asarray(spec["O"], float).tolist(),
        "imbalance_reflexivity": round(radius(Kimb), 12),      # 12 decimals: identical on every LAPACK
        "endogenous_fraction": [float(endo[inst == i].mean()) for i in range(NI)],
        "reflexivity": round(radius(K), 12),
        "misclassification": spec["eps"], "error_repeat": spec["kap"],
        "misclassified_share": [float(flip[inst == i].mean()) for i in range(NI)],
        "imbalance_next_generation_matrix": Kimb.round(12).tolist(),
        "followon_composition": C.round(12).tolist(),
        "followon_count_variance": round(followon_var(spec["burst"]), 6),
        "expected_trades": [round(float(x), 1) for x in trades],
        "n_trades": int(len(t)), "n_by_instrument": np.bincount(inst, minlength=NI).tolist(),
        "kernel": {"cS": spec["cS"], "gS": spec["gS"], "cO": spec["cO"], "gO": spec["gO"]},
        "level": spec["level"], "burst": spec["burst"], "base_rate": spec["m"], "amp": spec["amp"],
        "peak": spec["peak"], "seed": spec["seed"],
    }


def write_record(folder, t, inst, obs, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        fh.write(f"{0.0:.3f},{RECORD_S:.3f}\n")
    with open(folder / f"{prefix}trades.csv", "w", newline="\n") as fh:
        fh.write("time,instrument,side\n")
        fh.write("".join(f"{a:.3f},{b},{'buy' if c > 0 else 'sell'}\n" for a, b, c in zip(t, inst, obs)))


def one_spec(name, out_dir, offset=0):
    spec = SPECS[name]
    sim = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out_dir)
    write_record(out, sim[0], sim[1], sim[2])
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
            write_record(out_dir / "environment" / "data" / ds, sim[0], sim[1], sim[2])
            rec = dev[ds] = truth_record(spec, *sim)
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_record(out_dir / "tests" / "data" / ds, sim[0], sim[1], sim[2], prefix="hidden_")
            rec = hidden[ds] = truth_record(spec, *sim)
        print(f"{name:18s} trades={rec['n_trades']:6d} Rimb={rec['imbalance_reflexivity']:.3f} "
              f"R={rec['reflexivity']:.3f} f={np.round(rec['endogenous_fraction'], 3)}")
    with open(out_dir / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(hidden, indent=1))
    if dev_truth_path:
        with open(dev_truth_path, "w", newline="\n") as fh:
            fh.write(json.dumps(dev, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--expected":
        for name, spec in SPECS.items():
            _, trades = expected_counts(spec)
            K, Kimb = signed_matrices(spec)
            print(f"{name:18s} trades={trades.sum():7.0f} R={radius(K):.3f} Rimb={radius(Kimb):.3f} "
                  f"per-inst={np.round(trades)}")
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

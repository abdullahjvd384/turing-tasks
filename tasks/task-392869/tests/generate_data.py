"""Synthetic trade records for followon-print-reflexivity (task 392869).

Each dataset: the trades of three instruments (labels 0, 1, 2) of one exchange that trades around the clock, a
continuous 30-day record, times in seconds from 00:00 of the first day, rounded to the millisecond.

Generative model
  Decisions. Every trade belongs to one trading decision. The decision's first trade is its PRIMARY trade; a
  decision executed as a burst has FOLLOW-ON trades after it. A decision is exogenous or evoked by one earlier
  trade, its parent.
    * Exogenous primary trades of instrument i: a Cox process with intensity m_i * L_i(t) * s_i(hour), with the
      daily shape s_i(h) = 1 + amp_i cos(2 pi (h - peak_i) / 24) and a hidden activity level L_i (mean 1,
      log-normal marginal, exogenous, the three instruments independent with one law). Level forms:
        jump        a fresh log-normal value at the events of a Poisson process (mean spacing tau)
        logou       exp of a stationary Ornstein-Uhlenbeck process (correlation time tau) on a 10-s grid
        semimarkov  gamma(3) regimes of mean length tau, a fresh log-normal value per regime
      All three satisfy corr(L(t), L(t + u)) >= 1 - u / 1200 for u >= 30 s (jump / semimarkov: corr equals the
      probability of no change, >= 1 - u / tau with tau >= 1500 s, for every u; logou: constant on a 10-s grid,
      corr >= 1 - kappa (u + 10) / tau with kappa = sd^2 e^{sd^2} / (e^{sd^2} - 1), which is >= 1 - u / 1200 for
      u >= 10 s' / (1 - s'), s' = 1200 kappa / tau; at most 26 s on the shipped specifications, facts.txt).
      The level starts three hours before the record (stationary at time 0).
    * Bursts. With probability p a decision (exogenous or evoked) is a burst: n >= 1 follow-on trades follow its
      primary trade at delays in [0.01, 2] s (true clock); n ~ 1 + Poisson(nu), geometric (mean nmean) or
      uniform on 1..nmax; each follow-on trade's instrument from row mix[i] (i = instrument of the primary trade);
      delays exp (truncated, scale), unif or beta(a, b) on the window. The same law for exogenous and evoked
      decisions, at every time and level. Follow-on trades never start bursts.
    * Responses (role-dependent). Every trade evokes decisions: a PRIMARY trade of instrument j evokes
      Poisson(BP[i][j]) decisions on instrument i, a FOLLOW-ON trade of instrument j evokes Poisson(BL[i][j]);
      BL <= BP entrywise. The primary trades of the evoked decisions follow the evoking trade at delays from the
      truncated Lomax density g_j(s) prop. to (1 + s / c_j)^-(1 + gamma_j) on [0, 600] s (same for both roles).
    * Causes. All trades of an evoked decision are endogenous (their parent is the decision's parent); all trades
      of an exogenous decision are exogenous.
  Simulation is in the cluster representation, so every trade carries its role, cause and parent. Trades after
  the end of the record are dropped; nothing exists before time 0.

Ground truth (known by construction, nothing fitted)
  primary_response = BP, followon_response = BL (generating parameters);
  reflexivity R = spectral radius of K = BP + BL C, the decision-level next-generation matrix (K[i][j] = expected
  number of instrument-i decisions evoked directly by the trades of one decision whose primary trade is on j),
  C[k][j] = p E[n] mix[j][k] = expected number of follow-on trades on instrument k of such a decision;
  endogenous_fraction = realised share of endogenous trades among the recorded trades of each instrument.
  Diagnostics (not graded): the trade-weighted pooled matrix and its decision-level radius, realised shares.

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
WARMUP_S = 3 * 3600.0


def leg_matrix(stay):
    """Follow-on instrument distribution per primary instrument: stay on the primary's instrument with
    probability `stay`, otherwise one of the other two with equal probability."""
    off = (1.0 - stay) / 2.0
    return [[stay if a == b else off for b in range(NI)] for a in range(NI)]


# BP / BL: responses of primary and follow-on trades (rows: instrument of the evoked decision, columns: instrument
# of the evoking trade); c, g: Lomax scale (s) and tail exponent per evoking instrument; m: exogenous decision rate
# (per s); amp, peak: daily shape; level: form, sd (log-sd), tau (s); burst: burst law.
SPECS = {
    "dev/dataset_1": dict(seed=91, BP=[[.30, .07, .00], [.07, .24, .05], [.00, .11, .28]],
                          BL=[[.08, .03, .00], [.02, .06, .02], [.00, .04, .10]], c=[4, 9, 6], g=[.5, .7, .6],
                          m=[.0013, .0012, .0013], amp=[.6, .4, .7], peak=[15, 16, 14],
                          level=dict(form="jump", sd=.6, tau=1800),
                          burst=dict(p=.25, law="poisson", nu=2.0, mix=leg_matrix(.8), delay="exp", scale=.6)),
    "dev/dataset_2": dict(seed=92, BP=[[.36, .05, .04], [.04, .32, .07], [.07, .04, .30]],
                          BL=[[.05, .02, .02], [.01, .09, .03], [.03, .01, .06]], c=[3, 7, 14], g=[.4, .6, .8],
                          m=[.0013, .0014, .0013], amp=[.5, .7, .4], peak=[16, 15, 17],
                          level=dict(form="logou", sd=.55, tau=2400),
                          burst=dict(p=.20, law="geom", nmean=3.0, mix=leg_matrix(.7), delay="unif")),
    "dev/dataset_3": dict(seed=93, BP=[[.20, .15, .00], [.05, .14, .05], [.11, .07, .24]],
                          BL=[[.10, .06, .00], [.03, .07, .02], [.03, .04, .08]], c=[5, 3.5, 11], g=[.6, .45, .75],
                          m=[.0012, .0013, .0011], amp=[.9, .9, .7], peak=[14, 15, 16],
                          level=dict(form="semimarkov", sd=.65, tau=2000),
                          burst=dict(p=.30, law="fixed", nmax=5, mix=leg_matrix(.85), delay="beta", a=2.0, b=3.0)),
    "hidden/dataset_1": dict(seed=9101, BP=[[.28, .05, .08], [.08, .26, .00], [.04, .12, .22]],
                             BL=[[.07, .02, .03], [.02, .05, .00], [.01, .03, .06]], c=[3, 6, 4], g=[.5, .7, .6],
                             m=[.0013, .0013, .0014], amp=[.7, .5, .8], peak=[15, 14, 16],
                             level=dict(form="jump", sd=.6, tau=2700),
                             burst=dict(p=.25, law="poisson", nu=2.0, mix=leg_matrix(.75), delay="exp", scale=.5)),
    "hidden/dataset_2": dict(seed=9102, BP=[[.40, .04, .00], [.04, .34, .04], [.00, .04, .38]],
                             BL=[[.04, .00, .00], [.00, .06, .00], [.00, .00, .05]], c=[2.5, 5, 12], g=[.42, .6, .85],
                             m=[.0014, .0016, .0014], amp=[.4, .6, .5], peak=[17, 16, 15],
                             level=dict(form="logou", sd=.65, tau=3000),
                             burst=dict(p=.22, law="geom", nmean=2.8, mix=leg_matrix(.8), delay="unif")),
    "hidden/dataset_3": dict(seed=9103, BP=[[.22, .11, .00], [.14, .24, .00], [.03, .03, .18]],
                             BL=[[.06, .04, .00], [.04, .08, .00], [.03, .03, .18]], c=[4, 3, 8], g=[.55, .45, .7],
                             m=[.0012, .0010, .0017], amp=[.9, .8, .6], peak=[14, 15, 13],
                             level=dict(form="semimarkov", sd=.6, tau=1600),
                             burst=dict(p=.20, law="fixed", nmax=8, mix=leg_matrix(.6), delay="beta", a=3.0, b=2.0)),
    "hidden/dataset_4": dict(seed=9104, BP=[[.16, .03, .05], [.05, .15, .00], [.00, .05, .18]],
                             BL=[[.08, .01, .02], [.02, .08, .00], [.00, .03, .10]], c=[5, 3, 7], g=[.6, .5, .7],
                             m=[.0016, .0015, .0016], amp=[.6, .6, .6], peak=[15, 15, 15],
                             level=dict(form="jump", sd=.55, tau=1500),
                             burst=dict(p=.35, law="poisson", nu=1.5, mix=leg_matrix(.85), delay="exp", scale=.8)),
    "hidden/dataset_5": dict(seed=9105, BP=[[.26, .08, .00], [.08, .20, .08], [.00, .12, .26]],
                             BL=[[.03, .04, .00], [.05, .02, .04], [.00, .06, .03]], c=[9, 2.5, 4], g=[.8, .45, .6],
                             m=[.0015, .0015, .0015], amp=[.3, .7, .9], peak=[12, 18, 15],
                             level=dict(form="logou", sd=.6, tau=2000),
                             burst=dict(p=.20, law="geom", nmean=3.2, mix=leg_matrix(.6), delay="unif")),
    "hidden/dataset_6": dict(seed=9106, BP=[[.30, .02, .00], [.12, .24, .02], [.06, .12, .22]],
                             BL=[[.09, .00, .00], [.03, .07, .00], [.00, .03, .06]], c=[2.2, 6, 16], g=[.45, .65, .88],
                             m=[.0016, .0012, .0009], amp=[.8, .8, .8], peak=[16, 16, 16],
                             level=dict(form="semimarkov", sd=.7, tau=3600),
                             burst=dict(p=.25, law="fixed", nmax=6, mix=leg_matrix(.8), delay="exp", scale=.4)),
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


def followon_delays(rng, law, n):
    span = FOLLOW_HI - FOLLOW_LO
    if law["delay"] == "exp":
        s = law["scale"]
        x = -s * np.log(1.0 - rng.uniform(0.0, 1.0, n) * (1.0 - np.exp(-span / s)))
    elif law["delay"] == "unif":
        x = rng.uniform(0.0, span, n)
    else:
        x = span * rng.beta(law["a"], law["b"], n)
    return FOLLOW_LO + x


def simulate(spec, rng):
    """Returns time, instrument, role (0 primary, 1 follow-on), endo (0/1) and the role of the parent trade (-1 for
    exogenous decisions), sorted by recorded time."""
    resp = (np.asarray(spec["BP"], float), np.asarray(spec["BL"], float))
    law = spec["burst"]
    tt, ii, role, endo, parent = [], [], [], [], []

    def execute(t0, i, cause, par):
        """Record one decision: its primary trade at t0 and, for a burst, its follow-on trades."""
        tt.append(t0); ii.append(i); role.append(0); endo.append(cause); parent.append(par)
        if rng.uniform() < law["p"]:
            n = followon_count(rng, law)
            legs = rng.choice(NI, n, p=law["mix"][i])
            for leg, dl in zip(legs, followon_delays(rng, law, n)):
                if t0 + dl < RECORD_S:
                    tt.append(t0 + dl); ii.append(int(leg)); role.append(1); endo.append(cause); parent.append(par)

    for i in range(NI):
        starts, vals = activity_level(rng, spec["level"])
        top = vals.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        cand = np.sort(rng.uniform(0.0, RECORD_S, rng.poisson(top * RECORD_S)))
        hour = (cand % DAY_S) / 3600.0
        lam = (vals[np.searchsorted(starts, cand, side="right") - 1] * spec["m"][i]
               * (1.0 + spec["amp"][i] * np.cos(2.0 * np.pi * (hour - spec["peak"][i]) / 24.0)))
        for t0 in cand[rng.uniform(0.0, 1.0, len(cand)) < lam / top]:
            execute(t0, i, 0, -1)
    gen = list(range(len(tt)))
    while gen:
        nxt = []
        for k in gen:
            j, tk, Bm = ii[k], tt[k], resp[role[k]]
            for i in range(NI):
                nk = rng.poisson(Bm[i, j])
                if nk:
                    for dl in lomax_delay(rng, spec["c"][j], spec["g"][j], nk):
                        if tk + dl < RECORD_S:
                            first = len(tt)
                            execute(tk + dl, i, 1, k)
                            nxt.extend(range(first, len(tt)))
        gen = nxt
    t = np.round(np.asarray(tt), 3)
    inst = np.asarray(ii); role = np.asarray(role); endo = np.asarray(endo); parent = np.asarray(parent)
    prole = np.where(parent >= 0, role[np.maximum(parent, 0)], -1)
    order = np.lexsort((inst, t))
    return t[order], inst[order], role[order], endo[order], prole[order]


def followon_composition(spec):
    """C[k][j]: expected number of follow-on trades on instrument k of a decision whose primary trade is on j."""
    law = spec["burst"]
    return law["p"] * followon_mean(law) * np.asarray(law["mix"], float).T


def next_generation(spec):
    BP = np.asarray(spec["BP"], float); BL = np.asarray(spec["BL"], float)
    return BP + BL @ followon_composition(spec)


def radius(M):
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def truth_record(spec, t, inst, role, endo, prole):
    BP = np.asarray(spec["BP"], float); BL = np.asarray(spec["BL"], float)
    C = followon_composition(spec)
    Kd = BP + BL @ C
    # diagnostics: what a single response matrix for every trade converges to (trade-weighted by role)
    share_fo = np.array([(role[inst == j] == 1).mean() for j in range(NI)])
    pooled = BP * (1.0 - share_fo)[None, :] + BL * share_fo[None, :]
    evoked_primary = (role == 0) & (endo == 1)
    return {
        "primary_response": BP.tolist(),
        "followon_response": BL.tolist(),
        "reflexivity": round(radius(Kd), 12),          # 12 decimals: identical on every LAPACK
        "endogenous_fraction": [float(endo[inst == i].mean()) for i in range(NI)],
        "next_generation_matrix": Kd.round(12).tolist(),
        "followon_composition": C.round(12).tolist(),
        "pooled_response_diag": pooled.round(6).tolist(),
        "pooled_reflexivity_diag": round(radius(pooled @ (np.eye(NI) + C)), 6),
        "followon_trade_share": [round(float(x), 6) for x in share_fo],
        "followon_parent_share": round(float((prole[evoked_primary] == 1).mean()), 6),
        "followon_count_variance": round(followon_var(spec["burst"]), 6),
        "n_trades": int(len(t)), "n_by_instrument": np.bincount(inst, minlength=NI).tolist(),
        "kernel": {"c": spec["c"], "gamma": spec["g"]}, "level": spec["level"], "burst": spec["burst"],
        "base_rate": spec["m"], "amp": spec["amp"], "peak": spec["peak"], "seed": spec["seed"],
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
              f"pooledR={rec['pooled_reflexivity_diag']:.3f} f={np.round(rec['endogenous_fraction'], 3)} "
              f"fo_parent={rec['followon_parent_share']:.3f}")
    with open(out_dir / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(hidden, indent=1))
    if dev_truth_path:
        with open(dev_truth_path, "w", newline="\n") as fh:
            fh.write(json.dumps(dev, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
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

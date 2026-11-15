"""Synthetic trade records for anticipated-block-reflexivity.

Generative model (per dataset: trades of three instruments k = 0, 1, 2 on one venue that trades around the clock,
a continuous record of 30 days, times in seconds from 00:00 of the first day, millisecond resolution):

  * Decisions. Every trade belongs to one decision; a decision's first trade is its PRIMARY trade.
      - exogenous decisions of instrument i: Cox process with intensity m_i * s_i(hour) * L_i(t),
            s_i(h) = 1 + amp_i * cos(2 pi (h - peak_i) / 24)       (mean 1, the same every day),
        L_i(t) = C(t) D_i(t) a hidden mean-1 log-normal ACTIVITY LEVEL, the product of a COMMON factor C (token news
        and venue-wide liquidity, shared by the three instruments) and an INSTRUMENT factor D_i (pair-specific
        liquidity); the four factor paths are exogenous and mutually independent, D_0, D_1, D_2 share one law, and
        each factor has its own form, log-sd and time scale per dataset:
          jump        a fresh log-normal value at the times of a Poisson process (mean spacing tau)
          logou       exp of a stationary Ornstein-Uhlenbeck process (correlation time tau), exact on a 10-s grid
          semimarkov  gamma(shape 3) regimes of mean tau, a fresh log-normal value per regime
        Each factor X(t) is log-normal with the same law at every t and corr(X(t), X(t + u)) >= 1 - u / 1200 for
        u >= 30 s (jump / semimarkov: corr = P(no switch in u) >= 1 - u / tau, tau >= 1500 s, for every u; logou:
        constant on a 10-s grid, corr >= 1 - kappa (u + 10) / tau with kappa = sd^2 e^{sd^2} / (e^{sd^2} - 1),
        which is >= 1 - u / 1200 from u = 30 s on the shipped sets; solution/evidence/facts.txt). The correlation
        of log L_i and log L_k (i != k) is sd_C^2 / (sd_C^2 + sd_D^2). Simulated from three hours before the
        record, so stationary at time 0;
      - evoked decisions: every trade of instrument j (whatever its role) evokes Poisson(B[i, j]) decisions on
        instrument i, whose primary trades follow at delays from the truncated Lomax density
            g_j(s) proportional to (1 + s / c_j)^(-(1 + gamma_j)),  0 <= s <= 600 s,  2 <= c_j <= 20,
            0.4 <= gamma_j <= 0.9;
      - ANTICIPATORY decisions: an exogenous decision executed as a burst is a BLOCK. Before its primary trade, a
        random number of anticipatory decisions occur (count law per dataset: poisson, geom on {0, 1, ...}, or zip =
        zero with probability w else 1 + Poisson(mu - 1)); each is a single trade, on an instrument drawn from row
        amix[i] of a row-stochastic matrix (i the block's primary instrument), at a lead time in [2, 60] s before the
        block's primary trade (true clock; lead shape per dataset: unif, exp truncated to the window, beta).
        Instruments and leads are independent of each other, of the count, of time, level and the block's legs.
        Anticipatory trades whose time would fall before 0 do not occur. Their cause is the block (a LATER
        decision): they are neither exogenous nor endogenous. They evoke decisions like every trade.
  * Bursts. With probability p an exogenous or evoked decision (never an anticipatory one) is executed as a
    BURST: its primary trade is followed by n >= 1 legs at delays in [0.01, 2] s; the law of n (poisson: 1 +
    Poisson(nu); geom: geometric with mean nmean; fixed: uniform on 1..nmax), the legs' instruments (row mix[i])
    and the delay shape (exp, unif, beta) differ between datasets and do not depend on the cause of the decision.
    Legs never lead bursts. Delays are drawn on the true clock, so a recorded delay can lie 1 ms outside a window.
  * Cause inheritance: every trade of a decision has the decision's cause. A trade is ENDOGENOUS if its decision
    was evoked by an earlier trade (that trade is the parent of every trade of the decision), ANTICIPATORY if its
    decision is an anticipatory one, exogenous otherwise.
  * Record window: exogenous decisions are simulated up to 60 s after the end, so a block just after the end can
    leave anticipatory trades inside the record; trades after the end are not recorded; no trade before 0 exists.

Branching matrix (trade level): A[i, j] = expected number of endogenous instrument-i trades whose parent is one
given instrument-j trade, counting every trade of each evoked decision: A = (I + M) B, M[i, k] = p E[n] mix[k][i].
Simulation uses the cluster representation, so every trade carries its role. Ground truth per dataset: A, its
spectral radius, the realised endogenous and anticipatory fractions per instrument. Nothing is fitted; the oracle
plays no part. All randomness comes from fixed per-dataset seeds; with numpy 1.26.4 a run reproduces every file
byte for byte.

Usage:
  python generate_data.py <out_dir> [--dev-truth FILE]
      writes <out_dir>/environment/data/dataset_{1,2,3}/, <out_dir>/tests/data/hidden_{1..6}/ and
      <out_dir>/tests/data/ground_truth.json; --dev-truth also writes the development truth
  python generate_data.py <out_dir> --only NAME --seed-offset K
      one specification (e.g. hidden/dataset_2) with seed + 1000 K into <out_dir> with its truth.json
"""
import json
import sys
from pathlib import Path

import numpy as np

D = 3
DAY = 86400.0
N_DAYS = 30
T_END = N_DAYS * DAY
CUT = 600.0
LEG_LO, LEG_HI = 0.01, 2.0
LEAD_LO, LEAD_HI = 2.0, 60.0
WARM = 3 * 3600.0


# B: decision-level evocation matrix (rows: instrument of the evoked decision, columns: instrument of the evoking
# trade); c, g: Lomax scale (s) and tail exponent per evoking instrument; m: exogenous base rate (decisions per s);
# amp, peak: time-of-day shape; level: form, sd (log-sd), tau (s); burst: burst law; antic: anticipation law.
# Mixing matrices are row-stochastic, row = instrument of the primary trade (bursts) or of the block (antic).
SPECS = {
    "dev/dataset_1": dict(seed=70, B=[[.20, .05, .00], [.06, .18, .04], [.00, .08, .19]], c=[4, 9, 6], g=[.5, .7, .6],
                          m=[.00085, .00080, .00085], amp=[.6, .4, .7], peak=[15, 16, 14],
                          level=dict(common=dict(form="jump", sd=.45, tau=2400),
                                     idio=dict(form="logou", sd=.40, tau=1900)),
                          burst=dict(p=.30, law="poisson", nu=1.8, delay="exp", scale=.6,
                                     mix=[[.80, .12, .08], [.10, .80, .10], [.06, .14, .80]]),
                          antic=dict(law="poisson", mu=1.8, lead="unif",
                                     mix=[[.65, .20, .15], [.15, .60, .25], [.20, .20, .60]])),
    "dev/dataset_2": dict(seed=71, B=[[.26, .04, .04], [.04, .24, .06], [.06, .04, .22]], c=[3, 7, 14], g=[.4, .6, .8],
                          m=[.00070, .00075, .00070], amp=[.5, .7, .4], peak=[16, 15, 17],
                          level=dict(common=dict(form="logou", sd=.50, tau=3000),
                                     idio=dict(form="semimarkov", sd=.30, tau=2000)),
                          burst=dict(p=.25, law="geom", nmean=3.0, delay="unif",
                                     mix=[[.70, .15, .15], [.20, .70, .10], [.15, .15, .70]]),
                          antic=dict(law="geom", mu=2.0, lead="beta", a=2.0, b=2.0,
                                     mix=[[.55, .25, .20], [.20, .60, .20], [.15, .25, .60]])),
    "dev/dataset_3": dict(seed=72, B=[[.14, .12, .00], [.04, .08, .04], [.09, .06, .16]], c=[5, 3.5, 11], g=[.6, .45, .75],
                          m=[.00095, .00100, .00090], amp=[.9, .8, .7], peak=[14, 15, 16],
                          level=dict(common=dict(form="semimarkov", sd=.40, tau=2000),
                                     idio=dict(form="jump", sd=.50, tau=1800)),
                          burst=dict(p=.35, law="fixed", nmax=5, delay="beta", a=2.0, b=3.0,
                                     mix=[[.85, .10, .05], [.075, .85, .075], [.05, .10, .85]]),
                          antic=dict(law="zip", w=.3, mu=2.2, lead="exp", scale=15.0,
                                     mix=[[.75, .15, .10], [.10, .70, .20], [.10, .20, .70]])),
    "hidden/dataset_1": dict(seed=6231, B=[[.22, .04, .06], [.06, .20, .00], [.04, .10, .16]], c=[3, 6, 4], g=[.5, .7, .6],
                             m=[.00085, .00085, .00090], amp=[.7, .5, .8], peak=[15, 14, 16],
                             level=dict(common=dict(form="jump", sd=.50, tau=2700),
                                        idio=dict(form="jump", sd=.35, tau=1800)),
                             burst=dict(p=.30, law="poisson", nu=1.8, delay="exp", scale=.5,
                                        mix=[[.75, .15, .10], [.12, .75, .13], [.10, .15, .75]]),
                             antic=dict(law="poisson", mu=2.0, lead="unif",
                                        mix=[[.60, .25, .15], [.20, .60, .20], [.15, .25, .60]])),
    "hidden/dataset_2": dict(seed=6232, B=[[.32, .04, .00], [.04, .26, .04], [.00, .04, .30]], c=[2.5, 5, 12], g=[.42, .6, .85],
                             m=[.00060, .00065, .00060], amp=[.4, .6, .5], peak=[17, 16, 15],
                             level=dict(common=dict(form="logou", sd=.55, tau=3000),
                                        idio=dict(form="logou", sd=.35, tau=2400)),
                             burst=dict(p=.28, law="geom", nmean=2.8, delay="unif",
                                        mix=[[.80, .10, .10], [.10, .80, .10], [.12, .08, .80]]),
                             antic=dict(law="geom", mu=2.2, lead="beta", a=2.0, b=3.0,
                                        mix=[[.50, .30, .20], [.30, .50, .20], [.25, .25, .50]])),
    "hidden/dataset_3": dict(seed=6233, B=[[.18, .10, .00], [.12, .22, .00], [.00, .00, .02]], c=[4, 3, 8], g=[.55, .45, .7],
                             m=[.00079, .00066, .00123], amp=[.9, .8, .6], peak=[14, 15, 13],
                             level=dict(common=dict(form="semimarkov", sd=.45, tau=1600),
                                        idio=dict(form="logou", sd=.40, tau=2400)),
                             burst=dict(p=.35, law="fixed", nmax=6, delay="beta", a=3.0, b=2.0,
                                        mix=[[.65, .20, .15], [.15, .65, .20], [.20, .15, .65]]),
                             antic=dict(law="zip", w=.25, mu=2.2, lead="exp", scale=10.0,
                                        mix=[[.70, .20, .10], [.15, .70, .15], [.10, .20, .70]])),
    "hidden/dataset_4": dict(seed=6234, B=[[.10, .00, .04], [.04, .10, .00], [.00, .04, .13]], c=[5, 3, 7], g=[.6, .5, .7],
                             m=[.00130, .00120, .00135], amp=[.6, .6, .6], peak=[15, 15, 15],
                             level=dict(common=dict(form="jump", sd=.40, tau=1500),
                                        idio=dict(form="semimarkov", sd=.40, tau=2000)),
                             burst=dict(p=.40, law="poisson", nu=1.4, delay="exp", scale=.8,
                                        mix=[[.85, .08, .07], [.07, .85, .08], [.08, .07, .85]]),
                             antic=dict(law="poisson", mu=1.6, lead="beta", a=4.0, b=1.5,
                                        mix=[[.55, .20, .25], [.25, .55, .20], [.20, .25, .55]])),
    "hidden/dataset_5": dict(seed=6235, B=[[.20, .06, .00], [.06, .16, .06], [.00, .10, .20]], c=[9, 2.5, 4], g=[.8, .45, .6],
                             m=[.00085, .00080, .00080], amp=[.3, .7, .9], peak=[12, 18, 15],
                             level=dict(common=dict(form="logou", sd=.45, tau=2000),
                                        idio=dict(form="jump", sd=.40, tau=3000)),
                             burst=dict(p=.30, law="geom", nmean=3.2, delay="unif",
                                        mix=[[.60, .25, .15], [.20, .60, .20], [.15, .25, .60]]),
                             antic=dict(law="zip", w=.4, mu=2.5, lead="unif",
                                        mix=[[.50, .35, .15], [.25, .50, .25], [.15, .35, .50]])),
    "hidden/dataset_6": dict(seed=6236, B=[[.04, .26, .00], [.00, .04, .26], [.26, .00, .04]], c=[2.2, 6, 16], g=[.45, .65, .88],
                             m=[.00087, .00087, .00087], amp=[.8, .8, .8], peak=[16, 16, 16],
                             level=dict(common=dict(form="semimarkov", sd=.55, tau=3600),
                                        idio=dict(form="logou", sd=.40, tau=2000)),
                             burst=dict(p=.33, law="fixed", nmax=5, delay="exp", scale=.4,
                                        mix=[[.80, .10, .10], [.10, .80, .10], [.10, .10, .80]]),
                             antic=dict(law="geom", mu=1.8, lead="beta", a=1.5, b=4.0,
                                        mix=[[.80, .12, .08], [.08, .80, .12], [.12, .08, .80]])),
}


# ----------------------------------------------------------------------------------------------- laws

def lomax(rng, c, g, n):
    z = 1.0 - (1.0 + CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def day_shape(hour, amp, peak):
    return 1.0 + amp * np.cos(2.0 * np.pi * (hour - peak) / 24.0)


def level(rng, lev, horizon):
    """Piecewise-constant mean-1 level on [0, horizon): (breakpoints from 0, values)."""
    sd, tau = lev["sd"], lev["tau"]
    if lev["form"] == "logou":
        dt = 10.0
        n = int((horizon + WARM) / dt) + 1
        a = np.exp(-dt / tau)
        x = np.empty(n)
        x[0] = sd * rng.normal()
        e = rng.normal(0.0, sd * np.sqrt(1.0 - a * a), n)
        for k in range(1, n):
            x[k] = a * x[k - 1] + e[k]
        skip = int(WARM / dt)
        return np.arange(n - skip) * dt, np.exp(x[skip:] - 0.5 * sd * sd)
    ts = [-WARM]
    while ts[-1] < horizon:
        ts.append(ts[-1] + (rng.exponential(tau) if lev["form"] == "jump" else rng.gamma(3.0, tau / 3.0)))
    ts = np.asarray(ts[:-1])
    lv = np.exp(sd * rng.normal(0.0, 1.0, len(ts)) - 0.5 * sd * sd)
    k0 = np.searchsorted(ts, 0.0, side="right") - 1
    ts, lv = ts[k0:].copy(), lv[k0:]
    ts[0] = 0.0
    return ts, lv


def n_legs(rng, bl):
    if bl["law"] == "poisson":
        return 1 + int(rng.poisson(bl["nu"]))
    if bl["law"] == "geom":
        return int(rng.geometric(1.0 / bl["nmean"]))
    return int(rng.integers(1, bl["nmax"] + 1))


def legs_mean(bl):
    return {"poisson": 1.0 + bl.get("nu", 0.0), "geom": bl.get("nmean", 0.0),
            "fixed": (1.0 + bl.get("nmax", 0)) / 2.0}[bl["law"]]


def legs_var(bl):
    """Variance of the number of legs of a decision (zero if it is not a burst)."""
    p = bl["p"]
    if bl["law"] == "poisson":
        m1, v = 1.0 + bl["nu"], bl["nu"]
    elif bl["law"] == "geom":
        m1 = bl["nmean"]; v = m1 * (m1 - 1.0)
    else:
        k = bl["nmax"]; m1 = (1.0 + k) / 2.0; v = (k * k - 1.0) / 12.0
    return p * (v + m1 * m1) - (p * m1) ** 2


def leg_delays(rng, bl, n):
    span = LEG_HI - LEG_LO
    if bl["delay"] == "exp":
        s = bl["scale"]
        x = -s * np.log(1.0 - rng.uniform(0.0, 1.0, n) * (1.0 - np.exp(-span / s)))
    elif bl["delay"] == "unif":
        x = rng.uniform(0.0, span, n)
    else:
        x = span * rng.beta(bl["a"], bl["b"], n)
    return LEG_LO + x


def n_antic(rng, al):
    if al["law"] == "poisson":
        return int(rng.poisson(al["mu"]))
    if al["law"] == "geom":                       # geometric on {0, 1, ...} with mean mu
        return int(rng.geometric(1.0 / (1.0 + al["mu"]))) - 1
    if al["law"] == "zip":                        # zero with probability w, else 1 + Poisson(mu - 1)
        return 0 if rng.uniform() < al["w"] else 1 + int(rng.poisson(al["mu"] - 1.0))
    raise ValueError(al["law"])


def antic_mean(al):
    return (1.0 - al["w"]) * al["mu"] if al["law"] == "zip" else al["mu"]


def antic_var(al):
    if al["law"] == "poisson":
        return al["mu"]
    if al["law"] == "geom":
        return al["mu"] * (1.0 + al["mu"])
    w, mu = al["w"], al["mu"]
    m1 = (1.0 - w) * mu
    m2 = (1.0 - w) * ((mu - 1.0) + mu * mu)
    return m2 - m1 * m1


def leads(rng, al, n):
    span = LEAD_HI - LEAD_LO
    if al["lead"] == "unif":
        x = rng.uniform(0.0, span, n)
    elif al["lead"] == "exp":
        s = al["scale"]
        x = -s * np.log(1.0 - rng.uniform(0.0, 1.0, n) * (1.0 - np.exp(-span / s)))
    else:
        x = span * rng.beta(al["a"], al["b"], n)
    return LEAD_LO + x


# ----------------------------------------------------------------------------------------------- simulation

# role codes: 0 exogenous primary, 1 leg of an exogenous decision, 2 evoked primary, 3 leg of an evoked decision,
# 4 anticipatory trade
def simulate(spec, rng):
    B = np.asarray(spec["B"], float)
    bl, al = spec["burst"], spec["antic"]
    tt, ii, rr = [], [], []

    def legs(t0, i, role):
        """Burst draw for a decision with primary trade (t0, i); returns the number of legs drawn."""
        if rng.uniform() >= bl["p"]:
            return 0
        n = n_legs(rng, bl)
        ins = rng.choice(D, n, p=bl["mix"][i])
        for k, dl in zip(ins, leg_delays(rng, bl, n)):
            if t0 + dl < T_END:
                tt.append(t0 + dl); ii.append(int(k)); rr.append(role)
        return n

    horizon = T_END + LEAD_HI
    cts, clv = level(rng, spec["level"]["common"], horizon)      # common factor C, shared by the three
    for i in range(D):
        ts, lv = level(rng, spec["level"]["idio"], horizon)        # instrument factor D_i
        top = clv.max() * lv.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        x = np.sort(rng.uniform(0.0, horizon, rng.poisson(top * horizon)))
        lam = (clv[np.searchsorted(cts, x, side="right") - 1] * lv[np.searchsorted(ts, x, side="right") - 1]
               * spec["m"][i] * day_shape((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i]))
        for t0 in x[rng.uniform(0.0, 1.0, len(x)) < lam / top]:
            if t0 < T_END:
                tt.append(t0); ii.append(i); rr.append(0)
            nl = legs(t0, i, 1)
            if nl > 0:                            # an exogenous block: anticipatory trades before it
                na = n_antic(rng, al)
                if na:
                    ins = rng.choice(D, na, p=al["mix"][i])
                    for k, ld in zip(ins, leads(rng, al, na)):
                        ta = t0 - ld
                        if 0.0 <= ta < T_END:
                            tt.append(ta); ii.append(int(k)); rr.append(4)
    gen = list(range(len(tt)))
    while gen:
        nxt = []
        for k in gen:
            j, tk = ii[k], tt[k]
            for i in range(D):
                nc = rng.poisson(B[i, j])
                if nc == 0:
                    continue
                for dl in lomax(rng, spec["c"][j], spec["g"][j], nc):
                    if tk + dl >= T_END:
                        continue
                    tt.append(tk + dl); ii.append(i); rr.append(2); nxt.append(len(tt) - 1)
                    k0 = len(tt)
                    legs(tk + dl, i, 3)
                    nxt.extend(range(k0, len(tt)))
        gen = nxt
    t = np.round(np.asarray(tt), 3); ins = np.asarray(ii, np.int64); role = np.asarray(rr, np.int64)
    o = np.lexsort((ins, t))
    return t[o], ins[o], role[o]


def trade_matrix(spec):
    """Trade-level branching matrix A = (I + M) B."""
    bl = spec["burst"]
    M = bl["p"] * legs_mean(bl) * np.asarray(bl["mix"], float).T
    return (np.eye(D) + M) @ np.asarray(spec["B"], float)


def truth_record(spec, t, ins, role):
    A = trade_matrix(spec)
    by = [role[ins == i] for i in range(D)]
    return {
        "branching_matrix": A.round(12).tolist(),
        "spectral_radius": round(float(np.max(np.abs(np.linalg.eigvals(A)))), 12),   # 12 decimals: every LAPACK
        "endogenous_fraction": [float(np.isin(r, (2, 3)).mean()) for r in by],
        "anticipatory_fraction": [float((r == 4).mean()) for r in by],
        "leg_share": [float(np.isin(r, (1, 3)).mean()) for r in by],
        "n_trades": int(len(t)), "n_by_instrument": np.bincount(ins, minlength=D).tolist(),
        "decision_matrix": spec["B"], "kernel": {"c": spec["c"], "gamma": spec["g"]}, "level": spec["level"],
        "burst": spec["burst"], "antic": spec["antic"], "base_rate": spec["m"], "amp": spec["amp"],
        "peak": spec["peak"], "seed": spec["seed"],
        "legs_variance": legs_var(spec["burst"]), "antic_mean": antic_mean(spec["antic"]),
        "antic_variance": antic_var(spec["antic"]),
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
    t, ins, role = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out_dir)
    write_dataset(out, t, ins)
    rec = truth_record(spec, t, ins, role)
    rec["seed_offset"] = offset
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    return rec


def main(out_dir, dev_truth_path=None):
    out_dir = Path(out_dir).resolve()
    hidden_truth, dev_truth = {}, {}
    for name, spec in SPECS.items():
        t, ins, role = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        if kind == "dev":
            write_dataset(out_dir / "environment" / "data" / ds, t, ins)
            rec = dev_truth[ds] = truth_record(spec, t, ins, role)
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(out_dir / "tests" / "data" / ds, t, ins, prefix="hidden_")
            rec = hidden_truth[ds] = truth_record(spec, t, ins, role)
        print(f"{name:18s} trades={rec['n_trades']:6d} rho={rec['spectral_radius']:.3f} "
              f"f={np.round(rec['endogenous_fraction'], 3)} a={np.round(rec['anticipatory_fraction'], 3)} "
              f"legs={np.round(rec['leg_share'], 3)}")
    with open(out_dir / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(hidden_truth, indent=1))
    if dev_truth_path:
        with open(Path(dev_truth_path).resolve(), "w", newline="\n") as fh:
            fh.write(json.dumps(dev_truth, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    dev = only = None; off = 0
    for flag in ("--dev-truth", "--only", "--seed-offset"):
        if flag in args:
            k = args.index(flag); val = args[k + 1]; del args[k:k + 2]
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

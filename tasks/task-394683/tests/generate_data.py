"""Synthetic trade records for split-order-reflexivity.

Generative model (per dataset: trades of three instruments k = 0, 1, 2 on one exchange that trades around the
clock, a continuous record of 60 days, trade times in seconds from 00:00 of the first day, millisecond
resolution):

  * Trading plans. Every trade belongs to a DECISION, and every decision belongs to a PLAN: a sequence of
    K >= 1 decisions on one instrument. A decision's first trade is its PRIMARY trade. The first decision of a
    plan is exogenous or evoked; every further decision of the plan has its primary trade a GAP after the
    primary trade of the previous decision of the same plan (gaps i.i.d. from one law on [30, 300] s per
    dataset: gamma, uniform or log-normal, truncated to the support by rejection). The plan-length law
    (geometric with continuation probability q, 1 + Poisson(nu), or uniform on 1..kmax; capped at KMAX = 12) is
    one law per dataset, the same for every instrument, independent of the gaps, of time, level and cause.
    Decisions whose primary trade would fall after the end of the record are not placed.
      - exogenous plans on instrument i start as a Cox process with intensity
            L_i(t) * m_i * s_i(hour of day),   s_i(h) = 1 + amp_i * cos(2 pi (h - peak_i) / 24)
        (the time-of-day shape has mean 1 and is the same every day) times a hidden ACTIVITY LEVEL L_i(t),
        mean 1, exogenous, independent between instruments. Its form differs between datasets:
          jump        Markov jump: a fresh log-normal level at the times of a Poisson process (mean spacing tau)
          logou       exp of a stationary Ornstein-Uhlenbeck process (correlation time tau), exact on a 10-s grid
          semimarkov  semi-Markov: gamma(shape 3) regimes with mean tau, a fresh log-normal level per regime
        L_i(t) is log-normal with the same law at every t, and every form satisfies
        corr(L_i(t), L_i(t + u)) >= 1 - u / 1200 for all u >= 30 s (jump and semimarkov: corr = P(no switch in
        u) >= 1 - u / tau with tau >= 1500 for every u; logou: constant on a 10-s grid, corr >= 1 - s (u + 10)
        with s = kappa(sigma) / tau, kappa = sigma^2 e^{sigma^2} / (e^{sigma^2} - 1), which is >= 1 - u / 1200
        from u = 25 s on the shipped sets). The level is simulated from three hours before the record so that it
        is stationary at time 0.
      - evoked plans: every trade of instrument j (whatever its role) evokes Poisson(B[i, j]) plans on
        instrument i, whose first primary trades follow it at delays from the truncated Lomax density
            g_j(s) proportional to (1 + s / c_j)^(-(1 + gamma_j)),  0 <= s <= 600 s,
        with 2 <= c_j <= 20 s and 0.4 <= gamma_j <= 0.9.
  * Bursts. With probability p, a decision is executed as a BURST: its primary trade is followed by n >= 1
    further trades at delays in [0.01, 2] s after it; the law of n (poisson: 1 + Poisson(nu); geom: geometric
    with mean nmean; fixed: uniform on 1..nmax), the instruments of these trades (row mix[i] of a mixing matrix,
    i the instrument of the primary trade) and the delay shape (exp, unif, beta) differ between datasets and do
    not depend on the cause of the decision or on its position in its plan. The later trades of a burst do not
    start bursts. (Delays are drawn before the times are rounded to the millisecond, so a recorded delay can
    differ from [0.01, 2] s by at most 1 ms; the same holds for the gaps of [30, 300] s.)
  * Cause inheritance: every trade of every decision of a plan has the plan's cause. A trade is ENDOGENOUS if its
    plan was evoked by an earlier trade (the evoking trade is the parent of every trade of the plan), exogenous
    otherwise. Trades after the end of the record are not recorded; no trade before time 0 exists.

The branching matrix (trade level): A[i, j] = expected number of endogenous instrument-i trades whose parent is
one given instrument-j trade, counting every trade of every decision of each evoked plan:
    A = (I + M) E[K] B,   M[i, k] = p * E[n] * mix[k][i],   E[K] = mean number of decisions per plan.
Simulation uses the cluster representation, so every trade carries its cause. Ground truth per dataset: A, its
spectral radius, and the realised endogenous fraction (share of endogenous trades among the recorded trades of
each instrument). Nothing is fitted; the oracle plays no part. All randomness comes from fixed per-dataset seeds;
with numpy 1.26.4 a run reproduces every file byte for byte.

Usage:
  python generate_data.py <out_dir> [--dev-truth FILE] [--only NAME] [--seed-offset K]
      writes <out_dir>/environment/data/dataset_{1,2,3}/, <out_dir>/tests/data/hidden_{1..6}/ and
      <out_dir>/tests/data/ground_truth.json; --dev-truth also writes the development truth;
      --only / --seed-offset write one specification with seed + 1000 K (calibration replicates).
"""
import json
import sys
from math import exp, factorial
from pathlib import Path

import numpy as np

D = 3
N_DAYS = 60
DAY = 86400.0
T_END = N_DAYS * DAY
L_CUT = 600.0
W_BURST = 2.0
BURST_MIN = 0.01
BURST_SPAN = W_BURST - BURST_MIN
BURN = 3 * 3600.0
GAP_LO, GAP_HI = 30.0, 300.0
KMAX = 12


def _mix(d):
    """Row-stochastic burst-instrument matrix with diagonal d."""
    o = (1.0 - d) / 2.0
    return [[d, o, o], [o, d, o], [o, o, d]]


# B: decision-level evocation matrix (plans evoked per trade; rows: instrument of the evoked plan, columns:
# instrument of the evoking trade); c, g: Lomax scale (s) and tail exponent per evoking instrument; m: exogenous
# plan rate (per s); amp, peak: time-of-day shape; level: form, sd (log-sd of the level), tau (s); burst: burst
# law; plan: plan-length law and gap law.
SPECS = {
    "dev/dataset_1": dict(seed=51, B=[[.13, .04, .00], [.04, .11, .02], [.00, .05, .12]], c=[5, 5, 5], g=[0.6, 0.6, 0.6],
                          m=[.0006, .0006, .0006], amp=[.6, .4, .7], peak=[15, 16, 14],
                          level=dict(form="jump", sd=.6, tau=1800),
                          burst=dict(p=.25, law="poisson", nu=2.0, mix=_mix(.8), delay="exp", scale=.6),
                          plan=dict(law="geom", q=.40, gap="gamma", gmean=90., gshape=6.)),
    "dev/dataset_2": dict(seed=52, B=[[.15, .02, .02], [.02, .13, .04], [.04, .02, .13]], c=[8, 8, 8], g=[0.5, 0.5, 0.5],
                          m=[.0006, .0006, .0006], amp=[.5, .7, .4], peak=[16, 15, 17],
                          level=dict(form="logou", sd=.55, tau=2400),
                          burst=dict(p=.20, law="geom", nmean=3.0, mix=_mix(.7), delay="unif"),
                          plan=dict(law="fixed", kmax=3, gap="unif", glo=40., ghi=200.)),
    "dev/dataset_3": dict(seed=53, B=[[.09, .08, .00], [.02, .05, .02], [.06, .04, .10]], c=[4, 4, 4], g=[0.7, 0.7, 0.7],
                          m=[.0008, .0008, .0007], amp=[.9, .9, .7], peak=[14, 15, 16],
                          level=dict(form="semimarkov", sd=.65, tau=2000),
                          burst=dict(p=.30, law="fixed", nmax=5, mix=_mix(.85), delay="beta", a=2.0, b=3.0),
                          plan=dict(law="poisson", nu=.7, gap="lognorm", gmed=70., gsd=.4)),
    "hidden/dataset_1": dict(seed=5101, B=[[.13, .02, .04], [.04, .12, .00], [.02, .06, .10]], c=[4, 4, 4], g=[0.55, 0.55, 0.55],
                             m=[.0006, .0006, .0006], amp=[.7, .5, .8], peak=[15, 14, 16],
                             level=dict(form="jump", sd=.6, tau=2700),
                             burst=dict(p=.25, law="poisson", nu=2.0, mix=_mix(.75), delay="exp", scale=.5),
                             plan=dict(law="geom", q=.45, gap="gamma", gmean=120., gshape=5.)),
    "hidden/dataset_2": dict(seed=5102, B=[[.13, .02, .00], [.02, .11, .02], [.00, .02, .12]], c=[3, 3, 3], g=[0.45, 0.45, 0.45],
                             m=[.0005, .0006, .0005], amp=[.4, .6, .5], peak=[17, 16, 15],
                             level=dict(form="logou", sd=.65, tau=3000),
                             burst=dict(p=.22, law="geom", nmean=2.8, mix=_mix(.8), delay="unif"),
                             plan=dict(law="fixed", kmax=4, gap="unif", glo=30., ghi=150.)),
    "hidden/dataset_3": dict(seed=5103, B=[[.12, .06, .00], [.08, .14, .00], [.00, .00, .00]], c=[6, 6, 6], g=[0.5, 0.5, 0.5],
                             m=[.0006, .0005, .0009], amp=[.9, .8, .6], peak=[14, 15, 13],
                             level=dict(form="semimarkov", sd=.6, tau=1600),
                             burst=dict(p=.20, law="fixed", nmax=8, mix=_mix(.6), delay="beta", a=3.0, b=2.0),
                             plan=dict(law="poisson", nu=.9, gap="lognorm", gmed=150., gsd=.3)),
    "hidden/dataset_4": dict(seed=5104, B=[[.07, .00, .02], [.02, .07, .00], [.00, .02, .09]], c=[5, 5, 5], g=[0.65, 0.65, 0.65],
                             m=[.0012, .0011, .0012], amp=[.6, .6, .6], peak=[15, 15, 15],
                             level=dict(form="jump", sd=.55, tau=1500),
                             burst=dict(p=.35, law="poisson", nu=1.5, mix=_mix(.85), delay="exp", scale=.8),
                             plan=dict(law="geom", q=.30, gap="gamma", gmean=60., gshape=8.)),
    "hidden/dataset_5": dict(seed=5105, B=[[.12, .04, .00], [.04, .10, .04], [.00, .06, .12]], c=[10, 10, 10], g=[0.8, 0.8, 0.8],
                             m=[.0007, .0006, .0006], amp=[.3, .7, .9], peak=[12, 18, 15],
                             level=dict(form="logou", sd=.6, tau=2000),
                             burst=dict(p=.20, law="geom", nmean=3.2, mix=_mix(.6), delay="unif"),
                             plan=dict(law="fixed", kmax=3, gap="lognorm", gmed=100., gsd=.5)),
    "hidden/dataset_6": dict(seed=5106, B=[[.02, .17, .00], [.00, .02, .17], [.17, .00, .02]], c=[2.5, 2.5, 2.5], g=[0.45, 0.45, 0.45],
                             m=[.0006, .0006, .0006], amp=[.8, .8, .8], peak=[16, 16, 16],
                             level=dict(form="semimarkov", sd=.7, tau=3600),
                             burst=dict(p=.25, law="fixed", nmax=6, mix=_mix(.8), delay="exp", scale=.4),
                             plan=dict(law="poisson", nu=.6, gap="unif", glo=60., ghi=280.)),
}


def lomax_delays(rng, c, g, n):
    """n draws from the truncated Lomax density on [0, L_CUT] (inverse CDF)."""
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def shape(hour, amp, peak):
    return 1.0 + amp * np.cos(2.0 * np.pi * (hour - peak) / 24.0)


def level_path(rng, lev):
    """Piecewise-constant level on [0, T_END): (breakpoints starting at 0, values), mean 1."""
    sd, tau, form = lev["sd"], lev["tau"], lev["form"]
    if form == "logou":
        dt = 10.0
        n = int((T_END + BURN) / dt)
        a = np.exp(-dt / tau)
        x = np.empty(n)
        x[0] = sd * rng.normal()
        e = rng.normal(0.0, sd * np.sqrt(1.0 - a * a), n)
        for k in range(1, n):
            x[k] = a * x[k - 1] + e[k]
        skip = int(BURN / dt)
        return np.arange(n - skip) * dt, np.exp(x[skip:] - 0.5 * sd * sd)
    ts = [-BURN]
    while ts[-1] < T_END:
        ts.append(ts[-1] + (rng.exponential(tau) if form == "jump" else rng.gamma(3.0, tau / 3.0)))
    ts = np.asarray(ts[:-1])
    lv = np.exp(sd * rng.normal(0.0, 1.0, len(ts)) - 0.5 * sd * sd)
    first = np.searchsorted(ts, 0.0, side="right") - 1
    ts, lv = ts[first:].copy(), lv[first:]
    ts[0] = 0.0
    return ts, lv


def burst_size(rng, bl):
    if bl["law"] == "poisson":
        return 1 + int(rng.poisson(bl["nu"]))
    if bl["law"] == "geom":
        return int(rng.geometric(1.0 / bl["nmean"]))
    return int(rng.integers(1, bl["nmax"] + 1))


def burst_mean(bl):
    return {"poisson": 1.0 + bl.get("nu", 0.0), "geom": bl.get("nmean", 0.0), "fixed": (1.0 + bl.get("nmax", 0)) / 2.0}[bl["law"]]


def burst_delays(rng, bl, n):
    if bl["delay"] == "exp":
        s = bl["scale"]
        u = rng.uniform(0.0, 1.0, n)
        x = -s * np.log(1.0 - u * (1.0 - np.exp(-BURST_SPAN / s)))
    elif bl["delay"] == "unif":
        x = rng.uniform(0.0, BURST_SPAN, n)
    else:
        x = BURST_SPAN * rng.beta(bl["a"], bl["b"], n)
    return BURST_MIN + x


def plan_length(rng, pl):
    """Number of decisions of one plan (capped at KMAX)."""
    if pl["law"] == "geom":
        k = int(rng.geometric(1.0 - pl["q"]))
    elif pl["law"] == "poisson":
        k = 1 + int(rng.poisson(pl["nu"]))
    else:
        k = int(rng.integers(1, pl["kmax"] + 1))
    return min(k, KMAX)


def plan_pmf(pl):
    """P(K = k), k = 1..KMAX (the cap folded into KMAX)."""
    if pl["law"] == "geom":
        q = pl["q"]
        p = np.array([(1 - q) * q ** (k - 1) for k in range(1, KMAX + 1)])
    elif pl["law"] == "poisson":
        nu = pl["nu"]
        p = np.array([exp(-nu) * nu ** (k - 1) / factorial(k - 1) for k in range(1, KMAX + 1)])
    else:
        p = np.array([1.0 / pl["kmax"] if k <= pl["kmax"] else 0.0 for k in range(1, KMAX + 1)])
    p[-1] += 1.0 - p.sum()
    return p


def plan_mean(pl):
    return float(np.dot(np.arange(1, KMAX + 1), plan_pmf(pl)))


def gap_draw(rng, pl):
    """One gap between the primary trades of consecutive decisions of a plan, on [GAP_LO, GAP_HI]."""
    while True:
        if pl["gap"] == "gamma":
            x = rng.gamma(pl["gshape"], pl["gmean"] / pl["gshape"])
        elif pl["gap"] == "unif":
            x = rng.uniform(pl["glo"], pl["ghi"])
        else:
            x = pl["gmed"] * np.exp(pl["gsd"] * rng.normal())
        if GAP_LO <= x <= GAP_HI:
            return x


def simulate(spec, rng):
    """Cluster representation. cause: 0 exogenous primary, 1 later trade of an exogenous burst, 2 endogenous
    primary, 3 later trade of an endogenous burst. role: 0 primary trade of a plan's first decision, 1 primary
    trade of a continuation decision, 2 later trade of a burst."""
    B = np.asarray(spec["B"], float)
    bl, pl = spec["burst"], spec["plan"]
    times, inst, cause, role, plan_id = [], [], [], [], []
    counter = [0]

    def add_plan(t0, i, base):
        """Places every decision of one plan whose first primary trade is at t0; returns all its trades."""
        pid = counter[0]; counter[0] += 1
        out = []
        k = plan_length(rng, pl)
        t = t0
        for pos in range(k):
            if pos > 0:
                t = t + gap_draw(rng, pl)
            if t >= T_END:
                break
            times.append(t); inst.append(i); cause.append(base); role.append(0 if pos == 0 else 1); plan_id.append(pid)
            out.append(len(times) - 1)
            if rng.uniform() < bl["p"]:
                nf = burst_size(rng, bl)
                regs = rng.choice(D, nf, p=bl["mix"][i])
                for r, dl in zip(regs, burst_delays(rng, bl, nf)):
                    if t + dl < T_END:
                        times.append(t + dl); inst.append(int(r)); cause.append(base + 1); role.append(2); plan_id.append(pid)
                        out.append(len(times) - 1)
        return out

    frontier = []
    for i in range(D):
        ts, lv = level_path(rng, spec["level"])
        lam_max = lv.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        n = rng.poisson(lam_max * T_END)
        x = np.sort(rng.uniform(0.0, T_END, n))
        reg = np.searchsorted(ts, x, side="right") - 1
        lam = lv[reg] * spec["m"][i] * shape((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i])
        keep = rng.uniform(0.0, 1.0, n) < lam / lam_max
        for t0 in x[keep]:
            frontier.extend(add_plan(t0, i, 0))
    while frontier:
        nxt = []
        for k in frontier:
            j, tk = inst[k], times[k]
            for i in range(D):
                nc = rng.poisson(B[i, j])
                if nc:
                    for dl in lomax_delays(rng, spec["c"][j], spec["g"][j], nc):
                        if tk + dl < T_END:
                            nxt.extend(add_plan(tk + dl, i, 2))
        frontier = nxt
    times = np.round(np.asarray(times), 3); inst = np.asarray(inst); cause = np.asarray(cause)
    role = np.asarray(role); plan_id = np.asarray(plan_id)
    order = np.lexsort((inst, times))
    return times[order], inst[order], cause[order], role[order], plan_id[order]


def branching(spec):
    """Trade-level branching matrix A = (I + M) E[K] B."""
    bl = spec["burst"]
    M = bl["p"] * burst_mean(bl) * np.asarray(bl["mix"], float).T
    return (np.eye(D) + M) @ (plan_mean(spec["plan"]) * np.asarray(spec["B"], float))


def truth_record(spec, times, inst, cause, role):
    A = branching(spec)
    return {
        "branching_matrix": A.round(12).tolist(),
        "spectral_radius": round(float(np.max(np.abs(np.linalg.eigvals(A)))), 12),   # 12 decimals: identical on every LAPACK
        "endogenous_fraction": [float(np.isin(cause[inst == i], (2, 3)).mean()) for i in range(D)],
        "burst_share": [float(np.isin(cause[inst == i], (1, 3)).mean()) for i in range(D)],
        "continuation_share": [float((role[inst == i] == 1).mean()) for i in range(D)],
        "n_trades": int(len(times)), "n_by_instrument": np.bincount(inst, minlength=D).tolist(),
        "plan_mean": round(plan_mean(spec["plan"]), 12), "decision_matrix": spec["B"],
        "kernel": {"c": spec["c"], "gamma": spec["g"]}, "level": spec["level"], "burst": spec["burst"],
        "plan": spec["plan"], "base_rate": spec["m"], "amp": spec["amp"], "peak": spec["peak"], "seed": spec["seed"],
    }


def write_dataset(folder, times, inst, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        fh.write(f"{0.0:.3f},{T_END:.3f}\n")
    with open(folder / f"{prefix}trades.csv", "w", newline="\n") as fh:
        fh.write("time,instrument\n")
        for t, r in zip(times, inst):
            fh.write(f"{t:.3f},{r}\n")


def run_one(name, out_dir, offset=0):
    """One specification with seed + 1000 * offset, written as a development-style folder with its truth."""
    spec = SPECS[name]
    times, inst, cause, role, _ = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out_dir)
    write_dataset(out, times, inst)
    rec = truth_record(spec, times, inst, cause, role)
    rec["seed_offset"] = offset
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    return rec


def main(out_dir, dev_truth_path=None):
    out_dir = Path(out_dir)
    hidden_truth, dev_truth = {}, {}
    for name, spec in SPECS.items():
        times, inst, cause, role, _ = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        if kind == "dev":
            write_dataset(out_dir / "environment" / "data" / ds, times, inst)
            rec = dev_truth[ds] = truth_record(spec, times, inst, cause, role)
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(out_dir / "tests" / "data" / ds, times, inst, prefix="hidden_")
            rec = hidden_truth[ds] = truth_record(spec, times, inst, cause, role)
        print(f"{name:18s} trades={rec['n_trades']:6d} rho={rec['spectral_radius']:.3f} "
              f"f={np.round(rec['endogenous_fraction'], 3)} burst={np.round(rec['burst_share'], 3)} "
              f"cont={np.round(rec['continuation_share'], 3)} EK={rec['plan_mean']:.3f}")
    with open(out_dir / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(hidden_truth, indent=1))
    if dev_truth_path:
        with open(dev_truth_path, "w", newline="\n") as fh:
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

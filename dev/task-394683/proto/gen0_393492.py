"""Synthetic trade records for trade-burst-reflexivity.

Generative model (per dataset: trades of three instruments k = 0, 1, 2 on one exchange that trades around the
clock, a continuous record of 30 days, trade times in seconds from 00:00 of the first day, millisecond
resolution):

  * Trading decisions. Every trade is executed as part of a decision; a decision's first trade is its
    PRIMARY trade. A decision's primary trade is either exogenous or evoked by an earlier trade:
      - exogenous primary trades of instrument i: a Cox process with intensity
            L_i(t) * m_i * s_i(hour of day),   s_i(h) = 1 + amp_i * cos(2 pi (h - peak_i) / 24)
        (the time-of-day shape has mean 1 and is the same every day) times a hidden ACTIVITY LEVEL L_i(t),
        mean 1, exogenous, independent between instruments. Its form differs between datasets:
          jump        Markov jump: a fresh log-normal level at the times of a Poisson process (mean spacing tau)
          logou       exp of a stationary Ornstein-Uhlenbeck process (correlation time tau), exact on a 10-s grid
          semimarkov  semi-Markov: gamma(shape 3) regimes with mean tau, a fresh log-normal level per regime
        L_i(t) is log-normal with the same law at every t, and every form satisfies
        corr(L_i(t), L_i(t + u)) >= 1 - u / 1200 for all u >= 30 s (the instruction's bound). jump and semimarkov:
        corr = P(no switch in u) >= 1 - u / tau with tau >= 1500, for every u >= 0. logou: the path is constant on
        a fixed 10-s grid, so two times u apart lie at most u + 10 s apart on the grid; the correlation of the
        log-normal level is convex in the lag with slope s = kappa(sigma) / tau at 0, kappa = sigma^2 e^{sigma^2} /
        (e^{sigma^2} - 1), so corr >= 1 - s (u + 10), which is >= 1 - u / 1200 when u >= 10 s' / (1 - s') with
        s' = 1200 s <= 0.714 on the shipped sets (u >= 25 s). The level is simulated from three hours before the
        record so that it is stationary at time 0.
      - evoked primary trades: every trade of instrument j (whatever its cause, including the later trades of
        a burst) evokes Poisson(B[i, j]) decisions on instrument i, whose primary trades follow it at delays
        drawn from the truncated Lomax density
            g_j(s) proportional to (1 + s / c_j)^(-(1 + gamma_j)),  0 <= s <= 600 s,
        with 2 <= c_j <= 20 s and 0.4 <= gamma_j <= 0.9.
  * Bursts. With probability p, a decision (exogenous or evoked) is executed as a BURST: its primary trade is
    followed by n >= 1 further trades at delays in [0.01, 2] s after it; the law of n (poisson: 1 + Poisson(nu);
    geom: geometric with mean nmean; fixed: uniform on 1..nmax), the instruments of these trades (row mix[i] of a
    mixing matrix, i the instrument of the primary trade) and the delay shape (exp, unif, beta) differ between
    datasets and do not depend on the cause of the decision. The later trades of a burst do not start bursts.
    (Delays are drawn before the times are rounded to the millisecond, so a recorded delay can differ from
    [0.01, 2] s by at most 1 ms.)
  * Cause inheritance: every trade of a decision has the decision's cause. A trade is ENDOGENOUS if its decision
    was evoked by an earlier trade (the evoking trade is the parent of every trade of the decision), exogenous
    otherwise. Trades after the end of the record are not recorded; no trade before time 0 exists.

The branching matrix (trade level): A[i, j] = expected number of instrument-i trades evoked by one instrument-j
trade, counting every trade of each evoked decision,
    A = (I + M) B,   M[i, k] = p * E[n] * mix[k][i]   (instrument-i later trades per decision on instrument k).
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
from pathlib import Path

import numpy as np

D = 3
N_DAYS = 30
DAY = 86400.0
T_END = N_DAYS * DAY
L_CUT = 600.0
W_BURST = 2.0
BURST_MIN = 0.01
BURST_SPAN = W_BURST - BURST_MIN
BURN = 3 * 3600.0


def _mix(d):
    """Row-stochastic burst-instrument matrix with diagonal d."""
    o = (1.0 - d) / 2.0
    return [[d, o, o], [o, d, o], [o, o, d]]


# B: decision-level evocation matrix (rows: instrument of the evoked decision, columns: instrument of the evoking
# trade); c, g: Lomax scale (s) and tail exponent per evoking instrument; m: exogenous base rate of decisions
# (per s); amp, peak: time-of-day shape; level: form, sd (log-sd of the level), tau (s); burst: burst law.
SPECS = {
    "dev/dataset_1": dict(seed=41, B=[[.25, .07, .00], [.07, .20, .04], [.00, .10, .22]], c=[4, 9, 6], g=[.5, .7, .6],
                          m=[.0011, .0010, .0011], amp=[.6, .4, .7], peak=[15, 16, 14],
                          level=dict(form="jump", sd=.6, tau=1800),
                          burst=dict(p=.25, law="poisson", nu=2.0, mix=_mix(.8), delay="exp", scale=.6)),
    "dev/dataset_2": dict(seed=42, B=[[.32, .04, .04], [.04, .28, .07], [.07, .04, .28]], c=[3, 7, 14], g=[.4, .6, .8],
                          m=[.0008, .0009, .0008], amp=[.5, .7, .4], peak=[16, 15, 17],
                          level=dict(form="logou", sd=.55, tau=2400),
                          burst=dict(p=.20, law="geom", nmean=3.0, mix=_mix(.7), delay="unif")),
    "dev/dataset_3": dict(seed=43, B=[[.15, .14, .00], [.04, .07, .04], [.10, .07, .18]], c=[5, 3.5, 11], g=[.6, .45, .75],
                          m=[.0013, .0014, .0012], amp=[.9, .9, .7], peak=[14, 15, 16],
                          level=dict(form="semimarkov", sd=.65, tau=2000),
                          burst=dict(p=.30, law="fixed", nmax=5, mix=_mix(.85), delay="beta", a=2.0, b=3.0)),
    "hidden/dataset_1": dict(seed=4101, B=[[.25, .04, .07], [.07, .22, .00], [.04, .11, .18]], c=[3, 6, 4], g=[.5, .7, .6],
                             m=[.0010, .0010, .0011], amp=[.7, .5, .8], peak=[15, 14, 16],
                             level=dict(form="jump", sd=.6, tau=2700),
                             burst=dict(p=.25, law="poisson", nu=2.0, mix=_mix(.75), delay="exp", scale=.5)),
    "hidden/dataset_2": dict(seed=4102, B=[[.40, .04, .00], [.04, .32, .04], [.00, .04, .36]], c=[2.5, 5, 12], g=[.42, .6, .85],
                             m=[.0007, .0008, .0007], amp=[.4, .6, .5], peak=[17, 16, 15],
                             level=dict(form="logou", sd=.65, tau=3000),
                             burst=dict(p=.22, law="geom", nmean=2.8, mix=_mix(.8), delay="unif")),
    "hidden/dataset_3": dict(seed=4103, B=[[.22, .11, .00], [.15, .26, .00], [.00, .00, .00]], c=[4, 3, 8], g=[.55, .45, .7],
                             m=[.0011, .0009, .0017], amp=[.9, .8, .6], peak=[14, 15, 13],
                             level=dict(form="semimarkov", sd=.6, tau=1600),
                             burst=dict(p=.20, law="fixed", nmax=8, mix=_mix(.6), delay="beta", a=3.0, b=2.0)),
    "hidden/dataset_4": dict(seed=4104, B=[[.11, .00, .04], [.04, .11, .00], [.00, .04, .15]], c=[5, 3, 7], g=[.6, .5, .7],
                             m=[.0018, .0016, .0019], amp=[.6, .6, .6], peak=[15, 15, 15],
                             level=dict(form="jump", sd=.55, tau=1500),
                             burst=dict(p=.35, law="poisson", nu=1.5, mix=_mix(.85), delay="exp", scale=.8)),
    "hidden/dataset_5": dict(seed=4105, B=[[.22, .07, .00], [.07, .18, .07], [.00, .11, .22]], c=[9, 2.5, 4], g=[.8, .45, .6],
                             m=[.0011, .0010, .0010], amp=[.3, .7, .9], peak=[12, 18, 15],
                             level=dict(form="logou", sd=.6, tau=2000),
                             burst=dict(p=.20, law="geom", nmean=3.2, mix=_mix(.6), delay="unif")),
    "hidden/dataset_6": dict(seed=4106, B=[[.04, .30, .00], [.00, .04, .30], [.30, .00, .04]], c=[2.2, 6, 16], g=[.45, .65, .88],
                             m=[.0011, .0011, .0011], amp=[.8, .8, .8], peak=[16, 16, 16],
                             level=dict(form="semimarkov", sd=.7, tau=3600),
                             burst=dict(p=.25, law="fixed", nmax=6, mix=_mix(.8), delay="exp", scale=.4)),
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


def simulate(spec, rng):
    """Cluster representation. cause: 0 exogenous primary, 1 later trade of an exogenous burst,
    2 evoked primary, 3 later trade of an evoked burst."""
    B = np.asarray(spec["B"], float)
    bl = spec["burst"]
    times, inst, cause = [], [], []

    def add_burst(t0, i, base):
        if rng.uniform() < bl["p"]:
            nf = burst_size(rng, bl)
            regs = rng.choice(D, nf, p=bl["mix"][i])
            for r, dl in zip(regs, burst_delays(rng, bl, nf)):
                if t0 + dl < T_END:
                    times.append(t0 + dl); inst.append(int(r)); cause.append(base + 1)

    for i in range(D):
        ts, lv = level_path(rng, spec["level"])
        lam_max = lv.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        n = rng.poisson(lam_max * T_END)
        x = np.sort(rng.uniform(0.0, T_END, n))
        reg = np.searchsorted(ts, x, side="right") - 1
        lam = lv[reg] * spec["m"][i] * shape((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i])
        keep = rng.uniform(0.0, 1.0, n) < lam / lam_max
        for t0 in x[keep]:
            times.append(t0); inst.append(i); cause.append(0)
            add_burst(t0, i, 0)
    frontier = list(range(len(times)))
    while frontier:
        nxt = []
        for k in frontier:
            j, tk = inst[k], times[k]
            for i in range(D):
                nc = rng.poisson(B[i, j])
                if nc:
                    for dl in lomax_delays(rng, spec["c"][j], spec["g"][j], nc):
                        if tk + dl < T_END:
                            times.append(tk + dl); inst.append(i); cause.append(2); nxt.append(len(times) - 1)
                            n0 = len(times)
                            add_burst(tk + dl, i, 2)
                            nxt.extend(range(n0, len(times)))
        frontier = nxt
    times = np.round(np.asarray(times), 3); inst = np.asarray(inst); cause = np.asarray(cause)
    order = np.lexsort((inst, times))
    return times[order], inst[order], cause[order]


def branching(spec):
    """Trade-level branching matrix A = (I + M) B."""
    bl = spec["burst"]
    M = bl["p"] * burst_mean(bl) * np.asarray(bl["mix"], float).T
    return (np.eye(D) + M) @ np.asarray(spec["B"], float)


def truth_record(spec, times, inst, cause):
    A = branching(spec)
    return {
        "branching_matrix": A.round(12).tolist(),
        "spectral_radius": round(float(np.max(np.abs(np.linalg.eigvals(A)))), 12),   # 12 decimals: identical on every LAPACK
        "endogenous_fraction": [float(np.isin(cause[inst == i], (2, 3)).mean()) for i in range(D)],
        "burst_share": [float(np.isin(cause[inst == i], (1, 3)).mean()) for i in range(D)],
        "n_trades": int(len(times)), "n_by_instrument": np.bincount(inst, minlength=D).tolist(),
        "decision_matrix": spec["B"], "kernel": {"c": spec["c"], "gamma": spec["g"]}, "level": spec["level"],
        "burst": spec["burst"], "base_rate": spec["m"], "amp": spec["amp"], "peak": spec["peak"], "seed": spec["seed"],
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
    times, inst, cause = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out_dir)
    write_dataset(out, times, inst)
    rec = truth_record(spec, times, inst, cause)
    rec["seed_offset"] = offset
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    return rec


def main(out_dir, dev_truth_path=None):
    out_dir = Path(out_dir)
    hidden_truth, dev_truth = {}, {}
    for name, spec in SPECS.items():
        times, inst, cause = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        if kind == "dev":
            write_dataset(out_dir / "environment" / "data" / ds, times, inst)
            rec = dev_truth[ds] = truth_record(spec, times, inst, cause)
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(out_dir / "tests" / "data" / ds, times, inst, prefix="hidden_")
            rec = hidden_truth[ds] = truth_record(spec, times, inst, cause)
        print(f"{name:18s} trades={rec['n_trades']:6d} rho={rec['spectral_radius']:.3f} "
              f"f={np.round(rec['endogenous_fraction'], 3)} burst={np.round(rec['burst_share'], 3)}")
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

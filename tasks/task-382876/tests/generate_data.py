"""Synthetic trade records for informed-trade-cascades.

Each dataset: the trades of three instruments (labels 0, 1, 2) on one exchange that trades around the clock, a
continuous 30-day record, times in seconds from 00:00 of the first day, rounded to the millisecond.

Forward model (cluster representation, so the cause of every trade is known by construction):

  Decisions. Every trade belongs to one trading decision; the decision's first trade is its primary trade.
    exogenous decisions on instrument i: primary trades from a Cox process with intensity
        L_i(t) * m_i * s_i(hour),   s_i(h) = 1 + amp_i cos(2 pi (h - peak_i) / 24)   (mean 1, same every day),
      L_i a hidden activity level, mean 1, independent between instruments, one law per dataset:
        jump        a fresh log-normal value at the events of a Poisson process (mean spacing tau)
        logou       exp of a stationary Ornstein-Uhlenbeck process (correlation time tau), exact on a 10-s grid
        semimarkov  gamma(3) regimes of mean length tau, a fresh log-normal value per regime
      started three hours before the record (stationary at time 0). L_i(t) has the same log-normal law at every
      t; corr(L_i(t), L_i(t + u)) >= 1 - u/1200 for every u >= 30 s (jump / semimarkov: >= 1 - u/tau, tau >= 1500 s;
      logou: constant on the 10-s grid, corr >= 1 - kappa (u + 10) / tau with kappa = s^2 e^{s^2} / (e^{s^2} - 1)).
    evoked decisions: a trade of instrument j evokes, on every instrument i, a Poisson number of decisions with
      mean B0[i][j] if the trade belongs to an EXOGENOUS decision and B1[i][j] if it belongs to an EVOKED decision
      (B0 >= B1 entrywise). Primary trades of evoked decisions follow the evoking trade (their parent) at
      delays drawn from the truncated Lomax density
          g_j(s) proportional to (1 + s / c_j)^(-(1 + gamma_j)),   0 <= s <= 600 s,
      2 <= c_j <= 20 s, 0.4 <= gamma_j <= 0.9, the same for both causes.
  Bursts. Every decision, exogenous or evoked, is a burst with probability p: its primary trade is followed by
    n >= 1 further trades at delays in [0.01, 2] s (law of n: 1 + Poisson(nu), geometric with mean nmean, or
    uniform on 1..nmax), each on an instrument drawn from row i of a mixing matrix (i = the primary trade's
    instrument), delays iid from one shape (truncated exponential, uniform, scaled beta). Further trades do not
    lead bursts of their own. Delays are drawn before rounding, so a recorded delay can lie up to 1 ms outside.
  Cause. Every trade has the cause of its decision: the trades of an evoked decision are endogenous (their parent
    is the decision's parent), those of an exogenous decision exogenous. The further trades of an exogenous burst
    are exogenous trades and evoke with B0. Trades after the end of the record are dropped; nothing precedes t=0.

Ground truth (from the generating parameters and the cause labels; nothing is fitted, the oracle plays no part):
  exogenous_response     B0
  endogenous_response    B1
  reflexivity          spectral radius of A1 = (I + M) B1, M[k][i] = p E[n] mix[i][k] (expected further trades on k
                       of one decision on i); A1[i][j] = expected number of endogenous instrument-i trades whose
                       parent is one given endogenous instrument-j trade, counting every trade of each evoked
                       decision; the radius is the growth factor per generation of every cascade
  endogenous_fraction  realised share of endogenous trades among the recorded trades of each instrument
Diagnostics only: reflexivity_pooled = spectral radius of (I + M) Bbar, Bbar[:, j] the trade-weighted average of
B0[:, j] and B1[:, j] over the realised causes of the instrument-j trades (what one pooled matrix converges to).

All randomness comes from fixed per-dataset seeds; with numpy 1.26.4 a run reproduces every file byte for byte.

Usage:
  python generate_data.py <out_dir> [--dev-truth FILE]
      writes <out_dir>/environment/data/dataset_{1,2,3}/, <out_dir>/tests/data/hidden_{1..6}/ and
      <out_dir>/tests/data/ground_truth.json (--dev-truth: also the development truth)
  python generate_data.py <out_dir> --only NAME --seed-offset K
      one specification (e.g. hidden/dataset_2) with seed + 1000 K, written as a development-style folder
      with truth.json (calibration realisations)
"""
import json
import sys
from pathlib import Path

import numpy as np

D = 3
DAY = 86400.0
T_END = 30 * DAY
SUPPORT = 600.0
BURST_LO, BURST_HI = 0.01, 2.0
WARMUP = 3 * 3600.0
OU_STEP = 10.0


def mix_matrix(d):
    """Burst-instrument matrix: diagonal d, the rest split evenly."""
    o = (1.0 - d) / 2.0
    return [[d, o, o], [o, d, o], [o, o, d]]


# B1: decisions evoked per trade of an evoked decision; B0: per trade of an exogenous decision (rows: instrument of
# the evoked decision, columns: instrument of the evoking trade). c, g: kernel scale (s) and tail exponent per
# evoking instrument. m: base rate of exogenous decisions (1/s); amp, peak: daily shape. level: form, sd (log-sd),
# tau (s). burst: p, size law, mix diagonal, delay shape.
SPECS = {
    "dev/dataset_1": dict(
        seed=81, B1=[[.20, .05, .00], [.04, .17, .04], [.00, .07, .19]], B0=[[.34, .12, .04], [.10, .30, .10], [.04, .13, .33]],
        c=[3.5, 8.0, 5.0], g=[.55, .75, .50], m=[.00105, .00100, .00110], amp=[.5, .6, .4], peak=[14, 15, 16],
        level=dict(form="jump", sd=.60, tau=2100),
        burst=dict(p=.26, law="poisson", nu=1.8, mix=.78, delay="exp", scale=.5)),
    "dev/dataset_2": dict(
        seed=82, B1=[[.24, .03, .04], [.04, .21, .03], [.03, .05, .22]], B0=[[.40, .09, .08], [.09, .36, .07], [.07, .10, .37]],
        c=[2.6, 6.5, 12.0], g=[.45, .65, .85], m=[0.00106, 0.00100, 0.00106], amp=[.7, .5, .6], peak=[16, 14, 15],
        level=dict(form="logou", sd=.55, tau=2700),
        burst=dict(p=.21, law="geom", nmean=2.9, mix=.70, delay="unif")),
    "dev/dataset_3": dict(
        seed=83, B1=[[.13, .09, .00], [.03, .08, .04], [.07, .05, .15]], B0=[[.27, .17, .03], [.08, .19, .09], [.14, .11, .29]],
        c=[6.0, 3.0, 10.0], g=[.65, .50, .70], m=[0.00102, 0.00102, 0.00090], amp=[.8, .8, .6], peak=[15, 14, 13],
        level=dict(form="semimarkov", sd=.65, tau=1900),
        burst=dict(p=.30, law="fixed", nmax=5, mix=.82, delay="beta", a=2.0, b=3.0)),
    "hidden/dataset_1": dict(
        seed=7081, B1=[[.21, .04, .05], [.06, .19, .00], [.03, .09, .16]], B0=[[.36, .10, .10], [.12, .33, .04], [.07, .16, .30]],
        c=[3.2, 5.5, 4.5], g=[.52, .72, .62], m=[0.00090, 0.00094, 0.00090], amp=[.6, .5, .8], peak=[15, 13, 16],
        level=dict(form="jump", sd=.62, tau=2500),
        burst=dict(p=.24, law="poisson", nu=2.1, mix=.76, delay="exp", scale=.45)),
    "hidden/dataset_2": dict(
        seed=7082, B1=[[.28, .03, .00], [.04, .25, .04], [.00, .04, .27]], B0=[[.44, .08, .03], [.08, .40, .08], [.03, .08, .43]],
        c=[2.4, 5.0, 11.0], g=[.42, .62, .86], m=[0.00095, 0.00106, 0.00098], amp=[.4, .6, .5], peak=[17, 16, 15],
        level=dict(form="logou", sd=.62, tau=3200),
        burst=dict(p=.22, law="geom", nmean=2.7, mix=.80, delay="unif")),
    "hidden/dataset_3": dict(
        seed=7083, B1=[[.20, .10, .00], [.13, .22, .00], [.00, .00, .08]], B0=[[.36, .18, .00], [.22, .38, .00], [.05, .05, .08]],
        c=[4.2, 3.0, 8.5], g=[.57, .46, .72], m=[0.00086, 0.00078, 0.00135], amp=[.9, .8, .6], peak=[14, 15, 13],
        level=dict(form="semimarkov", sd=.60, tau=1700),
        burst=dict(p=.20, law="fixed", nmax=7, mix=.62, delay="beta", a=3.0, b=2.0)),
    "hidden/dataset_4": dict(
        seed=7084, B1=[[.13, .00, .04], [.04, .13, .00], [.00, .04, .16]], B0=[[.20, .03, .06], [.06, .20, .03], [.03, .06, .24]],
        c=[5.2, 3.3, 7.0], g=[.60, .50, .68], m=[0.00132, 0.00128, 0.00140], amp=[.6, .6, .6], peak=[15, 15, 15],
        level=dict(form="jump", sd=.55, tau=1600),
        burst=dict(p=.34, law="poisson", nu=1.5, mix=.85, delay="exp", scale=.8)),
    "hidden/dataset_5": dict(
        seed=7085, B1=[[.21, .07, .00], [.06, .17, .07], [.00, .10, .21]], B0=[[.38, .14, .03], [.12, .30, .13], [.03, .18, .36]],
        c=[8.5, 2.7, 4.2], g=[.78, .47, .58], m=[0.00105, 0.00094, 0.00105], amp=[.3, .7, .9], peak=[12, 18, 15],
        level=dict(form="logou", sd=.60, tau=2100),
        burst=dict(p=.20, law="geom", nmean=3.1, mix=.60, delay="unif")),
    "hidden/dataset_6": dict(
        seed=7086, B1=[[.24, .02, .00], [.10, .20, .02], [.06, .10, .22]], B0=[[.40, .04, .02], [.20, .34, .04], [.12, .18, .36]],
        c=[2.2, 6.2, 15.0], g=[.44, .66, .88], m=[0.00080, 0.00062, 0.00055], amp=[.7, .6, .8], peak=[16, 15, 17],
        level=dict(form="semimarkov", sd=.70, tau=3400),
        burst=dict(p=.25, law="fixed", nmax=6, mix=.80, delay="exp", scale=.4)),
}


def kernel_draw(rng, c, g, n):
    """n delays from the truncated Lomax density on [0, SUPPORT] by inversion."""
    mass = 1.0 - (1.0 + SUPPORT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * mass) ** (-1.0 / g) - 1.0)


def daily_shape(hour, amp, peak):
    return 1.0 + amp * np.cos(2.0 * np.pi * (hour - peak) / 24.0)


def activity_level(rng, lev):
    """Piecewise-constant mean-1 level on [0, T_END): (breakpoints from 0, values)."""
    sd, tau = lev["sd"], lev["tau"]
    if lev["form"] == "logou":
        n = int((T_END + WARMUP) / OU_STEP)
        a = np.exp(-OU_STEP / tau)
        x = np.empty(n)
        x[0] = sd * rng.normal()
        eps = rng.normal(0.0, sd * np.sqrt(1.0 - a * a), n)
        for k in range(1, n):
            x[k] = a * x[k - 1] + eps[k]
        skip = int(WARMUP / OU_STEP)
        return np.arange(n - skip) * OU_STEP, np.exp(x[skip:] - 0.5 * sd * sd)
    edges = [-WARMUP]
    while edges[-1] < T_END:
        edges.append(edges[-1] + (rng.exponential(tau) if lev["form"] == "jump" else rng.gamma(3.0, tau / 3.0)))
    edges = np.asarray(edges[:-1])
    vals = np.exp(sd * rng.normal(0.0, 1.0, len(edges)) - 0.5 * sd * sd)
    first = np.searchsorted(edges, 0.0, side="right") - 1
    edges, vals = edges[first:].copy(), vals[first:]
    edges[0] = 0.0
    return edges, vals


def burst_count(rng, bl):
    if bl["law"] == "poisson":
        return 1 + int(rng.poisson(bl["nu"]))
    if bl["law"] == "geom":
        return int(rng.geometric(1.0 / bl["nmean"]))
    return int(rng.integers(1, bl["nmax"] + 1))


def burst_count_moments(bl):
    """Mean and variance of the number of further trades of a burst."""
    if bl["law"] == "poisson":
        return 1.0 + bl["nu"], bl["nu"]
    if bl["law"] == "geom":
        q = 1.0 / bl["nmean"]
        return bl["nmean"], (1.0 - q) / q ** 2
    k = bl["nmax"]
    return (1.0 + k) / 2.0, (k * k - 1.0) / 12.0


def burst_offsets(rng, bl, n):
    span = BURST_HI - BURST_LO
    if bl["delay"] == "exp":
        s = bl["scale"]
        x = -s * np.log(1.0 - rng.uniform(0.0, 1.0, n) * (1.0 - np.exp(-span / s)))
    elif bl["delay"] == "unif":
        x = rng.uniform(0.0, span, n)
    else:
        x = span * rng.beta(bl["a"], bl["b"], n)
    return BURST_LO + x


def simulate(spec, rng):
    """Returns times, instruments and roles (0 exogenous primary, 1 further trade of an exogenous decision,
    2 evoked primary, 3 further trade of an evoked decision), sorted by time."""
    impact = {0: np.asarray(spec["B0"], float), 1: np.asarray(spec["B1"], float)}
    bl = spec["burst"]
    mix = mix_matrix(bl["mix"])
    times, inst, role = [], [], []

    def execute(t0, i, evoked):
        """Record the decision's primary trade at t0 and its further trades; returns their indices."""
        base = 2 if evoked else 0
        idx = [len(times)]
        times.append(t0); inst.append(i); role.append(base)
        if rng.uniform() < bl["p"]:
            nf = burst_count(rng, bl)
            legs = rng.choice(D, nf, p=mix[i])
            for leg, dl in zip(legs, burst_offsets(rng, bl, nf)):
                if t0 + dl < T_END:
                    idx.append(len(times))
                    times.append(t0 + dl); inst.append(int(leg)); role.append(base + 1)
        return idx

    frontier = []
    for i in range(D):
        edges, vals = activity_level(rng, spec["level"])
        lam_max = vals.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        n = rng.poisson(lam_max * T_END)
        x = np.sort(rng.uniform(0.0, T_END, n))
        lam = vals[np.searchsorted(edges, x, side="right") - 1] * spec["m"][i] * \
            daily_shape((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i])
        for t0 in x[rng.uniform(0.0, 1.0, n) < lam / lam_max]:
            frontier.extend(execute(t0, i, False))
    while frontier:
        nxt = []
        for k in frontier:
            j, tk = inst[k], times[k]
            Bk = impact[0 if role[k] < 2 else 1]
            for i in range(D):
                nc = rng.poisson(Bk[i, j])
                if nc:
                    for dl in kernel_draw(rng, spec["c"][j], spec["g"][j], nc):
                        if tk + dl < T_END:
                            nxt.extend(execute(tk + dl, i, True))
        frontier = nxt
    times = np.round(np.asarray(times), 3)
    inst = np.asarray(inst)
    role = np.asarray(role)
    order = np.lexsort((inst, times))
    return times[order], inst[order], role[order]


def further_trades(spec):
    """M[k][i]: expected further trades on instrument k of one decision whose primary trade is on i."""
    bl = spec["burst"]
    return bl["p"] * burst_count_moments(bl)[0] * np.asarray(mix_matrix(bl["mix"]), float).T


def spectral_radius(A):
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def truth_record(spec, times, inst, role):
    M = further_trades(spec)
    B0 = np.asarray(spec["B0"], float)
    B1 = np.asarray(spec["B1"], float)
    endo = np.isin(role, (2, 3))
    n_j = np.bincount(inst, minlength=D).astype(float)
    exo_j = np.bincount(inst[~endo], minlength=D).astype(float)
    Bbar = (B0 * exo_j[None, :] + B1 * (n_j - exo_j)[None, :]) / n_j[None, :]
    bl = spec["burst"]
    return {
        "exogenous_response": B0.round(12).tolist(),
        "endogenous_response": B1.round(12).tolist(),
        "reflexivity": round(spectral_radius((np.eye(D) + M) @ B1), 12),   # 12 decimals: identical on every LAPACK
        "endogenous_fraction": [float(endo[inst == i].mean()) for i in range(D)],
        "reflexivity_exogenous_trades": round(spectral_radius((np.eye(D) + M) @ B0), 12),
        "reflexivity_pooled": round(spectral_radius((np.eye(D) + M) @ Bbar), 12),
        "further_trade_share": [float(np.isin(role[inst == i], (1, 3)).mean()) for i in range(D)],
        "n_trades": int(len(times)), "n_by_instrument": n_j.astype(int).tolist(),
        "burst_size_variance": burst_count_moments(bl)[1],
        "kernel": {"c": spec["c"], "gamma": spec["g"]}, "level": spec["level"], "burst": bl,
        "base_rate": spec["m"], "amp": spec["amp"], "peak": spec["peak"], "seed": spec["seed"],
    }


def write_dataset(folder, times, inst, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        fh.write(f"{0.0:.3f},{T_END:.3f}\n")
    with open(folder / f"{prefix}trades.csv", "w", newline="\n") as fh:
        fh.write("time,instrument\n")
        fh.writelines(f"{t:.3f},{r}\n" for t, r in zip(times, inst))


def run_one(name, out_dir, offset=0):
    spec = SPECS[name]
    times, inst, role = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out_dir)
    write_dataset(out, times, inst)
    rec = truth_record(spec, times, inst, role)
    rec["seed_offset"] = offset
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    return rec


def main(out_dir, dev_truth_path=None):
    out_dir = Path(out_dir)
    hidden_truth, dev_truth = {}, {}
    for name, spec in SPECS.items():
        times, inst, role = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        if kind == "dev":
            write_dataset(out_dir / "environment" / "data" / ds, times, inst)
            rec = dev_truth[ds] = truth_record(spec, times, inst, role)
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(out_dir / "tests" / "data" / ds, times, inst, prefix="hidden_")
            rec = hidden_truth[ds] = truth_record(spec, times, inst, role)
        print(f"{name:18s} trades={rec['n_trades']:6d} R={rec['reflexivity']:.3f} R_pooled={rec['reflexivity_pooled']:.3f} "
              f"f={np.round(rec['endogenous_fraction'], 3)}")
    with open(out_dir / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(hidden_truth, indent=1))
    if dev_truth_path:
        with open(dev_truth_path, "w", newline="\n") as fh:
            fh.write(json.dumps(dev_truth, indent=1))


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
        print(json.dumps(run_one(opts["--only"], args[0], int(opts.get("--seed-offset", 0))))[:300])
    else:
        main(args[0], opts.get("--dev-truth"))

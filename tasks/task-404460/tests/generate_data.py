"""Synthetic trade records for hot-potato-reflexivity.

Generative model (per dataset: trades of three instruments k = 0, 1, 2 on one exchange that trades around the
clock, a continuous record of 30 days, trade times in seconds from 00:00 of the first day, millisecond
resolution):

  * Trading decisions. Every trade is executed as part of a decision; a decision's first trade is its
    PRIMARY trade. A decision is either exogenous or evoked by one earlier trade (its parent):
      - exogenous primary trades of instrument i: a Cox process with intensity
            L_i(t) * m_i * s_i(hour of day),   s_i(h) = 1 + amp_i * cos(2 pi (h - peak_i) / 24)
        (the time-of-day shape has mean 1 and is the same every day) times a hidden ACTIVITY LEVEL L_i(t),
        mean 1, exogenous, independent between instruments, the same law for the three instruments. Its form
        differs between datasets:
          jump        Markov jump: a fresh log-normal level at the times of a Poisson process (mean spacing tau)
          logou       exp of a stationary Ornstein-Uhlenbeck process (correlation time tau), exact on a 10-s grid
          semimarkov  semi-Markov: gamma(shape 3) regimes with mean tau, a fresh log-normal level per regime
        L_i(t) is log-normal with the same law at every t, and every form satisfies
        corr(L_i(t), L_i(t + u)) >= 1 - u / 1200 for all u >= 30 s (jump and semimarkov: corr = P(no switch in
        u) >= 1 - u / tau with tau >= 1500 for every u >= 0; logou: constant on a fixed 10-s grid, corr >=
        1 - s (u + 10) with s = kappa(sigma) / tau, kappa = sigma^2 e^{sigma^2} / (e^{sigma^2} - 1), which is
        >= 1 - u / 1200 from u = 25 s on the shipped sets). The level is simulated from three hours before the
        record so that it is stationary at time 0.
      - evoked decisions: every trade of instrument j (whatever its role, including the later trades of a
        burst) evokes Poisson(B[i, j]) decisions on instrument i, whose primary trades follow it at delays drawn
        from the truncated Lomax density
            g_j(s) proportional to (1 + s / c_j)^(-(1 + gamma_j)),  0 <= s <= 600 s,
        with 2 <= c_j <= 20 s and 0.4 <= gamma_j <= 0.9.
  * Bursts, with an INHERITED propensity. A decision is a BURST with probability
        pi0  if it is exogenous,
        piH  if it was evoked by a trade of a burst decision (the primary trade or a later trade of a burst),
        piS  if it was evoked by the trade of a single-trade decision;
    a burst's primary trade is followed by n >= 1 further trades at delays in [0.01, 2] s after it; the law of n
    (poisson: 1 + Poisson(nu); geom: geometric with mean nmean; fixed: uniform on 1..nmax), the instruments of
    these trades (row mix[i] of a mixing matrix, i the instrument of the primary trade, drawn independently of
    the delays) and the delay shape (exp, unif, beta) differ between datasets and are the same for every decision
    of a dataset. The later trades of a burst do not start bursts. (Delays are drawn before the times are rounded
    to the millisecond, so a recorded delay can differ from [0.01, 2] s by at most 1 ms.)
  * Cause inheritance: every trade of a decision has the decision's cause: ENDOGENOUS if the decision was evoked,
    exogenous otherwise. Trades after the end of the record are not recorded; no trade before time 0 exists.

Ground truth per dataset (nothing is fitted; the oracle plays no part):
  * decision_matrix B (the generating parameter): expected number of instrument-i decisions evoked by one
    instrument-j trade;
  * reflexivity_index R: the growth factor per generation of a cascade, lim_g (max_i E[Z_g^(i)])^(1/g), equal to
    the spectral radius of the next-generation mean matrix K over (instrument, burst status of the trade's
    decision) (next_generation below): a trade of instrument j in a decision of status s evokes B[k][j]
    decisions on k, each a burst with probability pi_s (contributing delta_ki + E[n] mix[k][i] trades on i of
    status burst) or a single trade (one trade on k of status single). E[Z_g^(i)] = 1^T K^g v_i with v_i the
    expected trades of an exogenous decision on i by type, so the limit is the spectral radius of K;
  * endogenous_fraction: the realised share of endogenous trades among the recorded trades of each instrument.
All randomness comes from fixed per-dataset seeds; with numpy 1.26.4 a run reproduces every file byte for byte.

Usage:
  python generate_data.py <out_dir> [--dev-truth FILE] [--only NAME --seed-offset K]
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


# B: decision matrix (rows: instrument of the evoked decision, columns: instrument of the evoking trade); c, g:
# Lomax scale (s) and tail exponent per evoking instrument; m: exogenous base rate of decisions (per s); amp, peak:
# time-of-day shape; level: form, sd (log-sd of the level), tau (s); burst: pi = (pi0, piS, piH) and the burst law.
SPECS = {
    "dev/dataset_1": dict(seed=51, B=[[.13, .04, .00], [.04, .11, .03], [.00, .05, .12]], c=[4, 9, 6], g=[.5, .7, .6],
                          m=[.00208, .00195, .00208], amp=[.6, .4, .7], peak=[15, 16, 14],
                          level=dict(form="jump", sd=.6, tau=1800),
                          burst=dict(pi=[.10, .05, .80], law="poisson", nu=2.0, mix=_mix(.8), delay="exp", scale=.6)),
    "dev/dataset_2": dict(seed=52, B=[[.15, .03, .03], [.03, .13, .04], [.04, .03, .13]], c=[3, 7, 14], g=[.4, .6, .8],
                          m=[.00156, .00168, .00156], amp=[.5, .7, .4], peak=[16, 15, 17],
                          level=dict(form="logou", sd=.55, tau=2400),
                          burst=dict(pi=[.14, .07, .75], law="geom", nmean=3.0, mix=_mix(.7), delay="unif")),
    "dev/dataset_3": dict(seed=53, B=[[.10, .09, .00], [.03, .06, .03], [.07, .05, .11]], c=[5, 3.5, 11], g=[.6, .45, .75],
                          m=[.00187, .00198, .00176], amp=[.9, .9, .7], peak=[14, 15, 16],
                          level=dict(form="semimarkov", sd=.65, tau=2000),
                          burst=dict(pi=[.08, .04, .82], law="fixed", nmax=6, mix=_mix(.85), delay="beta", a=2.0, b=3.0)),
    "hidden/dataset_1": dict(seed=4601, B=[[.13, .03, .05], [.05, .12, .00], [.03, .08, .11]], c=[3, 6, 4], g=[.5, .7, .6],
                             m=[.00165, .00165, .00176], amp=[.7, .5, .8], peak=[15, 14, 16],
                             level=dict(form="jump", sd=.6, tau=2700),
                             burst=dict(pi=[.12, .06, .78], law="poisson", nu=2.0, mix=_mix(.75), delay="exp", scale=.5)),
    "hidden/dataset_2": dict(seed=4602, B=[[.17, .03, .00], [.03, .14, .03], [.00, .03, .15]], c=[2.5, 5, 12], g=[.42, .6, .85],
                             m=[.00162, .00176, .00162], amp=[.4, .6, .5], peak=[17, 16, 15],
                             level=dict(form="logou", sd=.65, tau=3000),
                             burst=dict(pi=[.15, .08, .72], law="geom", nmean=2.8, mix=_mix(.8), delay="unif")),
    "hidden/dataset_3": dict(seed=4603, B=[[.10, .06, .00], [.07, .11, .00], [.00, .00, .05]], c=[4, 3, 8], g=[.55, .45, .7],
                             m=[.0016, .0014, .0022], amp=[.9, .8, .6], peak=[14, 15, 13],
                             level=dict(form="semimarkov", sd=.6, tau=1600),
                             burst=dict(pi=[.07, .04, .85], law="fixed", nmax=8, mix=_mix(.6), delay="beta", a=3.0, b=2.0)),
    "hidden/dataset_4": dict(seed=4604, B=[[.12, .00, .04], [.04, .12, .00], [.00, .04, .14]], c=[5, 3, 7], g=[.6, .5, .7],
                             m=[.00218, .00207, .0023], amp=[.6, .6, .6], peak=[15, 15, 15],
                             level=dict(form="jump", sd=.55, tau=1500),
                             burst=dict(pi=[.12, .05, .80], law="poisson", nu=1.5, mix=_mix(.85), delay="exp", scale=.8)),
    "hidden/dataset_5": dict(seed=4605, B=[[.14, .05, .00], [.05, .11, .05], [.00, .06, .14]], c=[9, 2.5, 4], g=[.8, .45, .6],
                             m=[.00218, .00207, .00207], amp=[.3, .7, .9], peak=[12, 18, 15],
                             level=dict(form="logou", sd=.6, tau=2000),
                             burst=dict(pi=[.06, .03, .80], law="geom", nmean=3.2, mix=_mix(.6), delay="unif")),
    "hidden/dataset_6": dict(seed=4606, B=[[.03, .17, .00], [.00, .03, .17], [.17, .00, .03]], c=[2.2, 6, 16], g=[.45, .65, .88],
                             m=[.00147, .00147, .00147], amp=[.8, .8, .8], peak=[16, 16, 16],
                             level=dict(form="semimarkov", sd=.7, tau=3600),
                             burst=dict(pi=[.10, .06, .80], law="fixed", nmax=6, mix=_mix(.8), delay="exp", scale=.4)),
}


def lomax_delays(rng, c, g, n):
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def shape(hour, amp, peak):
    return 1.0 + amp * np.cos(2.0 * np.pi * (hour - peak) / 24.0)


def level_path(rng, lev):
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


def burst_var(bl):
    return {"poisson": bl.get("nu", 0.0), "geom": bl.get("nmean", 1.0) * (bl.get("nmean", 1.0) - 1.0),
            "fixed": (bl.get("nmax", 1) ** 2 - 1) / 12.0}[bl["law"]]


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
    """Cluster representation. cause: 0 exogenous primary, 1 later trade of an exogenous decision, 2 evoked primary,
    3 later trade of an evoked decision. kind: 1 if the trade's decision is a burst, else 0."""
    B = np.asarray(spec["B"], float)
    bl = spec["burst"]
    pi0, piS, piH = bl["pi"]
    times, inst, cause, kind = [], [], [], []

    def add_decision(t0, i, base, p):
        """Primary trade at t0 on instrument i; a burst with probability p. Returns the new trade indices."""
        k0 = len(times)
        burst = rng.uniform() < p
        times.append(t0); inst.append(i); cause.append(base); kind.append(int(burst))
        if burst:
            nf = burst_size(rng, bl)
            regs = rng.choice(D, nf, p=bl["mix"][i])
            for r, dl in zip(regs, burst_delays(rng, bl, nf)):
                if t0 + dl < T_END:
                    times.append(t0 + dl); inst.append(int(r)); cause.append(base + 1); kind.append(1)
        return list(range(k0, len(times)))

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
            frontier.extend(add_decision(t0, i, 0, pi0))
    while frontier:
        nxt = []
        for k in frontier:
            j, tk = inst[k], times[k]
            p = piH if kind[k] else piS
            for i in range(D):
                nc = rng.poisson(B[i, j])
                if nc:
                    for dl in lomax_delays(rng, spec["c"][j], spec["g"][j], nc):
                        if tk + dl < T_END:
                            nxt.extend(add_decision(tk + dl, i, 2, p))
        frontier = nxt
    times = np.round(np.asarray(times), 3); inst = np.asarray(inst); cause = np.asarray(cause); kind = np.asarray(kind)
    order = np.lexsort((inst, times))
    return times[order], inst[order], cause[order], kind[order]


def next_generation(spec):
    """K[(i, a), (j, b)]: expected trades on instrument i in decisions of burst status a (index a*3 + i; a = 1
    burst, 0 single) evoked by one trade on instrument j whose decision has burst status b."""
    B = np.asarray(spec["B"], float)
    bl = spec["burst"]
    pi0, piS, piH = bl["pi"]
    C = np.eye(D) + burst_mean(bl) * np.asarray(bl["mix"], float).T   # trades on i per burst decision on k
    K = np.zeros((2 * D, 2 * D))
    for b, pb in ((0, piS), (1, piH)):
        K[D:, b * D:(b + 1) * D] = pb * (C @ B)
        K[:D, b * D:(b + 1) * D] = (1.0 - pb) * B
    return K


def stationary(spec):
    """Mean trade rates per (status, instrument) with the level at its mean 1, and the trade-weighted
    (#393492-style) trade-level matrix with its spectral radius."""
    bl = spec["burst"]
    pi0 = bl["pi"][0]
    m = np.asarray(spec["m"], float)
    C = np.eye(D) + burst_mean(bl) * np.asarray(bl["mix"], float).T
    K = next_generation(spec)
    mu = np.r_[(1.0 - pi0) * m, pi0 * (C @ m)]
    lam = np.linalg.solve(np.eye(2 * D) - K, mu)
    Aavg = np.zeros((D, D))
    for j in range(D):
        w = np.array([lam[j], lam[D + j]]); w = w / w.sum()
        Aavg[:, j] = w[0] * (K[:D, j] + K[D:, j]) + w[1] * (K[:D, D + j] + K[D:, D + j])
    return lam, Aavg


def truth_record(spec, times, inst, cause, kind):
    K = next_generation(spec)
    lam, Aavg = stationary(spec)
    return {
        "decision_matrix": np.asarray(spec["B"], float).round(12).tolist(),
        # 12 decimals: identical on every LAPACK
        "reflexivity_index": round(float(np.max(np.abs(np.linalg.eigvals(K)))), 12),
        "endogenous_fraction": [float(np.isin(cause[inst == i], (2, 3)).mean()) for i in range(D)],
        "burst_probability": list(spec["burst"]["pi"]),
        "rho_trade_weighted": round(float(np.max(np.abs(np.linalg.eigvals(Aavg)))), 12),
        "burst_trade_share": [float((kind[inst == i] == 1).mean()) for i in range(D)],
        "n_trades": int(len(times)), "n_by_instrument": np.bincount(inst, minlength=D).tolist(),
        "kernel": {"c": spec["c"], "gamma": spec["g"]}, "level": spec["level"], "burst": spec["burst"],
        "burst_size_mean": burst_mean(spec["burst"]), "burst_size_var": burst_var(spec["burst"]),
        "base_rate": spec["m"], "amp": spec["amp"], "peak": spec["peak"], "seed": spec["seed"],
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
    times, inst, cause, kind = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out_dir).resolve()
    write_dataset(out, times, inst)
    rec = truth_record(spec, times, inst, cause, kind)
    rec["seed_offset"] = offset
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    return rec


def main(out_dir, dev_truth_path=None):
    out_dir = Path(out_dir).resolve()
    hidden_truth, dev_truth = {}, {}
    for name, spec in SPECS.items():
        times, inst, cause, kind = simulate(spec, np.random.default_rng(spec["seed"]))
        kind_, ds = name.split("/")
        if kind_ == "dev":
            write_dataset(out_dir / "environment" / "data" / ds, times, inst)
            rec = dev_truth[ds] = truth_record(spec, times, inst, cause, kind)
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(out_dir / "tests" / "data" / ds, times, inst, prefix="hidden_")
            rec = hidden_truth[ds] = truth_record(spec, times, inst, cause, kind)
        print(f"{name:18s} trades={rec['n_trades']:6d} R={rec['reflexivity_index']:.3f} "
              f"(trade-weighted {rec['rho_trade_weighted']:.3f}) f={np.round(rec['endogenous_fraction'], 3)}")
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

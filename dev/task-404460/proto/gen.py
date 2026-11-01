"""Prototype generator for #404460 (heritable burstiness). Becomes tests/generate_data.py.

Model = #393492's (decisions, bursts after every primary trade, cause inheritance, hidden activity level,
truncated Lomax reaction kernel per parent instrument), with one change: the probability that a decision is a
burst depends on what started it:
    exogenous decision                                   pi0
    evoked by a trade of a single-trade decision         piS
    evoked by a trade of a burst decision                piH
Given that it is a burst, the number of later trades, their instruments and delays follow #393492's laws.

Truth: decision matrix B, the 6 x 6 next-generation matrix K over (instrument, decision is a burst), its
spectral radius (growth factor per generation), the realised endogenous share.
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
    o = (1.0 - d) / 2.0
    return [[d, o, o], [o, d, o], [o, o, d]]


SPECS = {
    "bench/b1": dict(seed=11, B=[[.14, .04, .00], [.04, .12, .03], [.00, .06, .13]], c=[4, 9, 6], g=[.5, .7, .6],
                     m=[.00156, .00143, .00156], amp=[.6, .4, .7], peak=[15, 16, 14],
                     level=dict(form="jump", sd=.6, tau=2400),
                     burst=dict(pi=[.10, .05, .80], law="poisson", nu=2.5, mix=_mix(.8), delay="exp", scale=.6)),
    "bench/b2": dict(seed=12, B=[[.153, .026, .026], [.026, .128, .042], [.042, .026, .128]], c=[3, 7, 14], g=[.4, .6, .8],
                     m=[.0013, .0013, .0012], amp=[.5, .7, .4], peak=[16, 15, 17],
                     level=dict(form="logou", sd=.6, tau=2400),
                     burst=dict(pi=[.15, .08, .75], law="geom", nmean=3.5, mix=_mix(.7), delay="unif")),
    "bench/b3": dict(seed=13, B=[[.102, .085, .00], [.026, .051, .026], [.068, .042, .102]], c=[5, 3.5, 11], g=[.6, .45, .75],
                     m=[.0017, .0018, .0016], amp=[.9, .9, .7], peak=[14, 15, 16],
                     level=dict(form="semimarkov", sd=.65, tau=2000),
                     burst=dict(pi=[.08, .04, .85], law="fixed", nmax=7, mix=_mix(.85), delay="beta", a=2.0, b=3.0)),
    "bench/b4": dict(seed=14, B=[[.12, .00, .045], [.045, .12, .00], [.00, .045, .15]], c=[5, 3, 7], g=[.6, .5, .7],
                     m=[.0019, .0018, .0020], amp=[.6, .6, .6], peak=[15, 15, 15],
                     level=dict(form="jump", sd=.55, tau=1500),
                     burst=dict(pi=[.12, .05, .80], law="poisson", nu=2.0, mix=_mix(.85), delay="exp", scale=.8)),
    "bench/b5": dict(seed=15, B=[[.142, .048, .00], [.048, .114, .048], [.00, .066, .142]], c=[9, 2.5, 4], g=[.8, .45, .6],
                     m=[.0021, .0019, .0019], amp=[.3, .7, .9], peak=[12, 18, 15],
                     level=dict(form="logou", sd=.6, tau=2000),
                     burst=dict(pi=[.06, .03, .80], law="geom", nmean=3.2, mix=_mix(.6), delay="unif")),
    "bench/b6": dict(seed=16, B=[[.026, .17, .00], [.00, .026, .17], [.17, .00, .026]], c=[2.2, 6, 16], g=[.45, .65, .88],
                     m=[.0014, .0014, .0014], amp=[.8, .8, .8], peak=[16, 16, 16],
                     level=dict(form="semimarkov", sd=.7, tau=3600),
                     burst=dict(pi=[.12, .06, .80], law="fixed", nmax=6, mix=_mix(.8), delay="exp", scale=.4)),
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
    rho = float(np.max(np.abs(np.linalg.eigvals(K))))
    return {
        "decision_matrix": np.asarray(spec["B"], float).round(12).tolist(),
        "reflexivity_index": round(rho, 12),
        "endogenous_fraction": [float(np.isin(cause[inst == i], (2, 3)).mean()) for i in range(D)],
        "burst_probability": list(spec["burst"]["pi"]),
        "rho_trade_weighted": round(float(np.max(np.abs(np.linalg.eigvals(Aavg)))), 6),
        "rho_B": round(float(np.max(np.abs(np.linalg.eigvals(np.asarray(spec["B"]))))), 6),
        "burst_trade_share": [float((kind[inst == i] == 1).mean()) for i in range(D)],
        "n_trades": int(len(times)), "n_by_instrument": np.bincount(inst, minlength=D).tolist(),
        "expected_trades": int(lam.sum() * T_END),
        "kernel": {"c": spec["c"], "gamma": spec["g"]}, "level": spec["level"], "burst": spec["burst"],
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
    spec = SPECS[name]
    times, inst, cause, kind = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out_dir)
    write_dataset(out, times, inst)
    rec = truth_record(spec, times, inst, cause, kind)
    rec["seed_offset"] = offset
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    return rec


if __name__ == "__main__":
    if sys.argv[1] == "--analytic":
        for name, spec in SPECS.items():
            lam, Aavg = stationary(spec)
            K = next_generation(spec)
            print(f"{name}: rhoK={max(abs(np.linalg.eigvals(K))):.3f} rhoAavg={max(abs(np.linalg.eigvals(Aavg))):.3f} "
                  f"rhoB={max(abs(np.linalg.eigvals(np.asarray(spec['B'])))):.3f} trades~{lam.sum() * T_END:.0f}")
    else:
        name, out, off = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0
        rec = run_one(name, out, off)
        print(name, off, rec["n_trades"], rec["reflexivity_index"], rec["rho_trade_weighted"],
              np.round(rec["endogenous_fraction"], 3), np.round(rec["burst_trade_share"], 3))

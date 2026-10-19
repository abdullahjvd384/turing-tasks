"""Synthetic sorting-hub fault generator for sorting-hub-fault-cascades.

Generative model (per dataset, D = 3 fault types of one parcel-sorting hub, 20 day shifts):

  lambda_i(t) = 1{t in a shift} * [ mu_i(t) + sum_j sum_{t_k^j < t} A[i, j] * g_j(t - t_k^j) ]

  * types: 0 = conveyor jams, 1 = scanner faults, 2 = sorting-robot stoppages
  * g_j: delay density of the faults of any type triggered by a type-j fault, a truncated power law
      (Lomax) g_j(s) proportional to (1 + s / c_j)^(-(1 + gamma_j)) on 0 <= s <= 600 s
      (c_j = 3-30 s, gamma_j = 0.4-0.9): a jam backs parcels up into the scanners and robots, a
      scanner fault sends parcels round the recirculation loop, a stopped robot blocks a chute;
      knock-on faults mostly follow within seconds to a minute, with a heavy tail out to 10 minutes.
  * shifts: day d runs from d*86400 + 34200 s (09:30) for 23400 s (to 16:00); nothing happens
      outside shifts and nothing carries over to the next day
  * mu_i(t) = L(t) * m[i] * s_i(tau), tau = time since the shift start, with the daily profile
      s_i(tau) = (1 + depth_i x^2 + skew_i x) / (1 + depth_i / 3),  x = 2 tau / 23400 - 1
    (mean 1 over the shift; identical every day) and a PARCEL-FLOW LEVEL L(t), one path per day
    shared by all three types: a hidden Markov jump process. A level is drawn at every shift start
    and again at the times of a Poisson process with mean spacing `dwell` seconds (4.7-8.5 min by
    dataset), each time independently from a lognormal distribution with mean 1 and log-standard-
    deviation 1.1 (trailer unloads and wave releases move the parcel flow abruptly). The
    instruction states that the level is random, shared, exogenous, independent across days, has a
    standard deviation at most 1.6 times its mean and a one-minute correlation of at least 0.8
    (exp(-60 / dwell) >= 0.807 here); its form (persistent jump regimes) is not stated.
  * outages: whole-minute intervals inside shifts where the hub's event log is down: faults still
      happen (and still trigger faults) but are not recorded
  * POLLED TIMESTAMPS: conveyor jams are logged by the conveyor controller to the millisecond.
      Scanner faults and robot stoppages reach the log only through the hub's control system, which
      polls the scanner controller and the robot fleet manager at irregular times (one poll schedule
      per source, gaps uniform on the spec's range, written to polls.csv); a fault that occurs at
      time t is stamped with the time of the first poll of its source after t. Every shift start and
      end and every outage start and end is a poll of both sources, so the interval between two
      consecutive polls lies entirely in recorded (or entirely in unrecorded) time.

Simulation uses the cluster (branching) representation, so every event carries a flag saying
whether it is a background (immigrant) or a triggered event. The ground-truth endogenous fraction
is the realised share of triggered events among the *recorded* events of each type.

This file is the source of every expected value the verifier uses: tests/data/ground_truth.json
(generating branching matrix, its spectral radius and the realised endogenous fractions from the
simulated parent labels) is written by main() below, together with the hidden and development
datasets. Nothing is fitted; the oracle plays no part. With numpy 1.26.4 (the version in both
images) a run reproduces every file byte for byte, because all randomness comes from the fixed
per-dataset seeds.

Usage:
  python generate_data.py <out_dir> [--dev-truth FILE]
      writes <out_dir>/environment/data/dataset_{1,2,3}/, <out_dir>/tests/data/hidden_{1..6}/ and
      <out_dir>/tests/data/ground_truth.json; --dev-truth also writes the development truth.
  Reproduce the shipped files (e.g. in the verifier image):
      python3 /tests/generate_data.py /tmp/regen && diff -r /tmp/regen/tests/data /tests/data
"""
import json
import sys
from pathlib import Path

import numpy as np

D = 3
N_DAYS = 20
DAY = 86400.0
OPEN = 34200.0
SESSION = 23400.0
POLLED = (1, 2)     # scanner faults and robot stoppages are stamped with the next poll of their source

# ----------------------------------------------------------------------------- parameter specs
# c, g: Lomax scale (s) and tail exponent of the delay density of each triggering type.
# lev_sd: log-standard-deviation of the shared parcel-flow level; dwell: mean regime length (s).
# m: mean background rate (faults per second); outage_frac: share of shift time with the log down.
# poll: (shortest, longest) gap in seconds between consecutive polls of source 1 and of source 2.
SPECS = {
    # development datasets (shipped to the agent, truth NOT shipped)
    "dev/dataset_1": dict(seed=931, lev_sd=1.1, dwell=350, A=[[.30, .08, .08], [.10, .26, .06], [.10, .08, .30]], c=[7, 10, 5], g=[.5, .6, .5],
                          m=[0.005, 0.0045, 0.004], depth=[5, 6, 4], skew=[.3, 0, -.3], outage_frac=.06, poll=[(30, 150), (40, 160)]),
    "dev/dataset_2": dict(seed=932, lev_sd=1.1, dwell=280, A=[[.20, .16, .00], [.06, .40, .06], [.00, .12, .34]], c=[9, 4.5, 14], g=[.6, .45, .7],
                          m=[0.0045, 0.003, 0.004], depth=[4, 7, 5], skew=[0, .6, .2], outage_frac=.09, poll=[(30, 150), (40, 160)]),
    "dev/dataset_3": dict(seed=933, lev_sd=1.1, dwell=460, A=[[.36, .00, .14], [.00, .06, .00], [.12, .06, .28]], c=[3.5, 9, 6], g=[.4, .7, .45],
                          m=[0.004, 0.006, 0.0045], depth=[6, 3, 7], skew=[-.4, .3, 0], outage_frac=.11, poll=[(30, 150), (40, 160)]),
    # hidden grading datasets (verifier image only)
    "hidden/dataset_1": dict(seed=921, lev_sd=1.1, dwell=300, A=[[.30, .08, .10], [.10, .28, .06], [.20, .12, .26]], c=[4, 6, 4.5], g=[.45, .55, .45],
                             m=[0.0045, 0.004, 0.004], depth=[5, 5, 6], skew=[0, .4, -.2], outage_frac=.07, poll=[(30, 150), (40, 160)]),
    "hidden/dataset_2": dict(seed=922, lev_sd=1.1, dwell=280, A=[[.36, .00, .10], [.12, .30, .10], [.00, .28, .34]], c=[4.5, 3.6, 4], g=[.45, .5, .5],
                             m=[0.003, 0.003, 0.003], depth=[4, 6, 5], skew=[.5, 0, -.5], outage_frac=.05, poll=[(30, 150), (40, 160)]),
    "hidden/dataset_3": dict(seed=923, lev_sd=1.1, dwell=400, A=[[.24, .16, .00], [.16, .26, .00], [.00, .00, .10]], c=[8, 5, 12], g=[.6, .5, .65],
                             m=[0.004, 0.0035, 0.0065], depth=[5, 5, 8], skew=[0, 0, .4], outage_frac=.08, poll=[(30, 150), (40, 160)]),
    "hidden/dataset_4": dict(seed=924, lev_sd=1.1, dwell=350, A=[[.16, .06, .00], [.08, .18, .06], [.22, .06, .16]], c=[4, 5, 4], g=[.5, .5, .45],
                             m=[0.0068, 0.006, 0.0072], depth=[7, 6, 8], skew=[.5, 0, -.4], outage_frac=.06, poll=[(30, 150), (40, 160)]),
    "hidden/dataset_5": dict(seed=925, lev_sd=1.1, dwell=510, A=[[.28, .10, .06], [.06, .24, .10], [.12, .22, .26]], c=[12, 4, 5], g=[.7, .45, .5],
                             m=[0.005, 0.0045, 0.004], depth=[3, 4, 3], skew=[.9, .8, .7], outage_frac=.13, poll=[(30, 150), (40, 160)]),
    "hidden/dataset_6": dict(seed=926, lev_sd=1.1, dwell=280, A=[[.20, .25, .25], [.30, .06, .00], [.30, .00, .06]], c=[4.5, 5, 3.5], g=[.45, .5, .4],
                             m=[0.005, 0.005, 0.005], depth=[6, 6, 6], skew=[0, 0, 0], outage_frac=.07, poll=[(30, 150), (40, 160)]),
}


L_CUT = 600.0   # kernel support: every triggered event occurs within 10 minutes of its parent


def lomax_delays(rng, c, g, n):
    """n draws from the truncated Lomax density on [0, L_CUT] (inverse CDF)."""
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def kernel_mean_delay(c, g):
    s = np.linspace(0.0, L_CUT, 600001)
    dens = (1.0 + s / c) ** (-(1.0 + g))
    integrate = getattr(np, "trapezoid", None) or np.trapz
    return float(integrate(s * dens, s) / integrate(dens, s))


def shape(tau, depth, skew):
    x = 2.0 * tau / SESSION - 1.0
    return (1.0 + depth * x * x + skew * x) / (1.0 + depth / 3.0)


def make_outages(rng, frac):
    """Non-overlapping outages of 10-40 whole minutes inside shifts, starting on whole minutes,
    totalling about frac of the shift time."""
    target = frac * N_DAYS * SESSION
    out, total = [], 0.0
    while total < target:
        d = int(rng.integers(N_DAYS))
        ln = 60.0 * int(rng.integers(10, 41))
        st = 60.0 * int(rng.integers(5, int((SESSION - ln - 300) // 60)))
        a, b = d * DAY + OPEN + st, d * DAY + OPEN + st + ln
        if any(not (b + 120 < a2 or a - 120 > b2) for a2, b2 in out):
            continue
        out.append((a, b)); total += ln
    return sorted(out)


def level_paths(rng, sd, dwell):
    """Shared parcel-flow level of every day: regime start times (offsets from the shift start, the
    first is 0) and the level of each regime (lognormal, mean 1)."""
    paths = {}
    for d in range(N_DAYS):
        ts = [0.0]
        while True:
            t = ts[-1] + rng.exponential(dwell)
            if t >= SESSION:
                break
            ts.append(t)
        lv = np.exp(sd * rng.normal(0.0, 1.0, len(ts)) - 0.5 * sd * sd)
        paths[d] = (np.asarray(ts), lv)
    return paths


def simulate(spec, rng):
    A = np.asarray(spec["A"], float)
    m = np.asarray(spec["m"], float); depth = spec["depth"]; skew = spec["skew"]
    paths = level_paths(rng, spec["lev_sd"], spec["dwell"])
    times, types, trig = [], [], []
    for d in range(N_DAYS):
        t0 = d * DAY + OPEN
        for i in range(D):
            ts, lv = paths[d]
            grid = np.linspace(0, SESSION, 2001)
            lam_max = lv.max() * m[i] * shape(grid, depth[i], skew[i]).max() * 1.0001
            n = rng.poisson(lam_max * SESSION)
            tau = rng.uniform(0, SESSION, n)
            reg = np.searchsorted(ts, tau, side="right") - 1
            keep = rng.uniform(0, 1, n) < lv[reg] * m[i] * shape(tau, depth[i], skew[i]) / lam_max
            for x in np.sort(tau[keep]):
                times.append(t0 + x); types.append(i); trig.append(False)
    frontier = list(range(len(times)))
    while frontier:
        nxt = []
        for k in frontier:
            j, tk = types[k], times[k]
            close = np.floor(tk / DAY) * DAY + OPEN + SESSION
            for i in range(D):
                nc = rng.poisson(A[i, j])
                if nc:
                    for dl in lomax_delays(rng, spec["c"][j], spec["g"][j], nc):
                        tc = tk + dl
                        if tc < close:
                            times.append(tc); types.append(i); trig.append(True); nxt.append(len(times) - 1)
        frontier = nxt
    times = np.round(np.asarray(times), 3); types = np.asarray(types); trig = np.asarray(trig)
    order = np.lexsort((types, times))
    times, types, trig = times[order], types[order], trig[order]
    outages = make_outages(rng, spec["outage_frac"])
    rec = np.ones(len(times), bool)
    for a, b in outages:
        rec &= ~((times >= a) & (times < b))
    n_regimes = int(sum(len(v[0]) for v in paths.values()))
    polls = make_polls(rng, outages, spec["poll"])
    return dict(times=times[rec], types=types[rec], trig=trig[rec], outages=outages, polls=polls, n_regimes=n_regimes,
                n_total=int(len(times)), n_unrecorded=int((~rec).sum()))


def recorded_windows(outages):
    """Shift time minus outages, as (start, end) pairs in time order."""
    win = []
    for d in range(N_DAYS):
        cur, end = d * DAY + OPEN, d * DAY + OPEN + SESSION
        for a, b in outages:
            if a >= cur and b <= end:
                win.append((cur, a)); cur = b
        win.append((cur, end))
    return [(a, b) for a, b in win if b > a]


def make_polls(rng, outages, poll):
    """Poll times of each polled source: every window start and end, and between them consecutive gaps
    drawn uniformly on that source's (shortest, longest) range, in milliseconds; the last gap of a
    window ends at the window end, so no gap is longer than the longest of the range."""
    polls = {}
    for src, (lo, hi) in zip(POLLED, poll):
        ts = []
        for a, b in recorded_windows(outages):
            x = a
            ts.append(a)
            while True:
                x = round(x + float(rng.uniform(lo, hi)), 3)
                if x >= b:
                    break
                ts.append(x)
            ts.append(b)
        polls[src] = np.unique(np.asarray(ts))
    return polls


def recorded_times(sim):
    """Recorded timestamps: a polled fault is stamped with the first poll of its source after it; jams
    keep their exact (millisecond) time."""
    t = sim["times"].copy()
    for src in POLLED:
        sel = sim["types"] == src
        p = sim["polls"][src]
        t[sel] = p[np.searchsorted(p, t[sel], side="right")]
    return t


def truth_record(spec, sim):
    A = np.asarray(spec["A"], float)
    f = [float(sim["trig"][sim["types"] == i].mean()) for i in range(D)]
    return {
        "branching_matrix": A.tolist(),
        "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A)))),
        "endogenous_fraction": f,
        "kernel": {"family": "truncated Lomax on [0, 600] s", "c": spec["c"], "gamma": spec["g"],
                   "mean_delay_s": [kernel_mean_delay(c, g) for c, g in zip(spec["c"], spec["g"])]},
        "baseline_mean_rate": spec["m"], "shape_depth": spec["depth"], "shape_skew": spec["skew"],
        "level_process": "shared Markov jump common to all types: fresh lognormal draw at each shift start and at Poisson switch times",
        "level_sd": spec["lev_sd"], "level_mean_dwell_s": spec["dwell"], "n_regimes": sim["n_regimes"],
        "n_recorded": int(len(sim["times"])), "n_recorded_by_type": np.bincount(sim["types"], minlength=D).tolist(),
        "n_unrecorded": sim["n_unrecorded"], "outage_frac": spec["outage_frac"], "seed": spec["seed"],
        "poll_gap_range_s": {str(k): list(v) for k, v in zip(POLLED, spec["poll"])},
        "n_polls": {str(k): int(len(sim["polls"][k])) for k in POLLED},
    }


def write_dataset(folder, sim, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    t, c = recorded_times(sim), sim["types"]
    order = np.lexsort((c, t))
    with open(folder / f"{prefix}shifts.csv", "w", newline="\n") as fh:
        fh.write("shift,start,end\n")
        for d in range(N_DAYS):
            fh.write(f"{d},{d * DAY + OPEN:.3f},{d * DAY + OPEN + SESSION:.3f}\n")
    with open(folder / f"{prefix}outages.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        for a, b in sim["outages"]:
            fh.write(f"{a:.3f},{b:.3f}\n")
    with open(folder / f"{prefix}polls.csv", "w", newline="\n") as fh:
        fh.write("source,time\n")
        for src in POLLED:
            for x in sim["polls"][src]:
                fh.write(f"{src},{x:.3f}\n")
    with open(folder / f"{prefix}faults.csv", "w", newline="\n") as fh:
        fh.write("time,type\n")
        for k in order:
            fh.write(f"{t[k]:.3f},{c[k]}\n")


def main(task_dir, dev_truth_path=None):
    task_dir = Path(task_dir)
    hidden_truth, dev_truth = {}, {}
    for name, spec in SPECS.items():
        sim = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        if kind == "dev":
            write_dataset(task_dir / "environment" / "data" / ds, sim)
            dev_truth[ds] = truth_record(spec, sim)
        else:
            # hidden files get their own names: they are different data from the dev files
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(task_dir / "tests" / "data" / ds, sim, prefix="hidden_")
            hidden_truth[ds] = truth_record(spec, sim)
        rec = (dev_truth if kind == "dev" else hidden_truth)[ds]
        print(f"{name:18s} recorded={rec['n_recorded']:6d} unrecorded={rec['n_unrecorded']:5d} "
              f"rho={rec['spectral_radius']:.3f} f={np.round(rec['endogenous_fraction'], 3)}")
    with open(task_dir / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(hidden_truth, indent=1))
    if dev_truth_path:
        with open(dev_truth_path, "w", newline="\n") as fh:
            fh.write(json.dumps(dev_truth, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    dev = None
    if "--dev-truth" in args:
        k = args.index("--dev-truth"); dev = args[k + 1]; del args[k:k + 2]
    if len(args) != 1:
        sys.exit("usage: python generate_data.py <out_dir> [--dev-truth FILE]")
    main(args[0], dev)

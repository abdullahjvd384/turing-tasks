"""Synthetic spike-train generator for spike-train-coupling-inference.

Generative model (per dataset, D = 3 recording channels of multi-unit activity, 20 trials).
All times are in MILLISECONDS.

  lambda_i(t) = 1{t in a trial} * [ mu_i(t) + sum_j sum_{t_k^j < t} A[i, j] * g_j(t - t_k^j) ]

  * g_j: delay density of the spikes evoked on any channel by a spike on channel j, a truncated
      power law (Lomax) g_j(s) proportional to (1 + s / c_j)^(-(1 + gamma_j)) on 0 <= s <= 600 ms:
    most evoked spikes follow within a few milliseconds (monosynaptic delays, c_j = 1-10 ms) and
    a heavy tail out to 600 ms carries the slower polysynaptic and recurrent reverberation.
  * trials: trial d starts at d*86400 + 34200 ms and ends 23400 ms later (23.4 s of recording,
    63 s inter-trial interval in which nothing is recorded and no spike evokes another)
  * mu_i(t) = L_i(t) * m[i] * s_i(tau), tau = time since the trial start, with the stimulus-locked
    rate profile s_i(tau) = (1 + depth_i x^2 + skew_i x) / (1 + depth_i / 3), x = 2 tau / 23400 - 1
    (mean 1 over the trial; the PROFILE is identical in every trial) and an EXCITABILITY LEVEL
    L_i(t): a hidden Markov jump process per (trial, channel). A level is drawn at every trial
    start and again at the times of a Poisson process with mean spacing `dwell` ms (0.42-1.2 s by
    dataset, the time scale of cortical up/down-like state changes), each time independently
    from a lognormal distribution with mean 1 and log-standard-deviation lev_sd (0.55-0.7 by
    dataset). States therefore persist for hundreds of milliseconds and their boundaries are not
    observed. The instruction states only that the level is random, varies within trials, is not
    influenced by the spikes, and the bound corr(L(t), L(t+u)) >= 1 - u/420 (true because every
    dwell is >= 420 ms and the correlation is exp(-u / dwell)); the form of the process
    (persistent states) has to be found in the data, e.g. from the correlation of counts at lags
    beyond the 600-ms kernel support, which spike-evoked excitation cannot produce.
  * intensity is zero outside trials: spikes that would be evoked after the trial end never occur
  * artifact windows: intervals inside trials where spikes still happen (and still evoke spikes)
    but are not recorded (amplifier saturation, movement artifacts)

Simulation uses the cluster (branching) representation, so every event carries a flag saying
whether it is a background (immigrant) or a triggered event. The ground-truth endogenous
fraction is the realised share of triggered events among the *recorded* events of each channel.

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
      python3 /tests/generate_data.py /tmp/regen && diff -r /tmp/regen/tests/data/hidden_1 /tests/data/hidden_1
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

# ----------------------------------------------------------------------------- parameter specs
# c, g: Lomax scale (ms) and tail exponent of the delay density of each triggering channel.
# lev_sd: log-standard-deviation of the excitability levels; dwell: mean state length (ms).
# m: mean background rate (spikes per ms); outage_frac: share of trial time in artifact windows.
SPECS = {
    # development datasets (shipped to the agent, truth NOT shipped)
    "dev/dataset_1": dict(seed=41, lev_sd=0.6, dwell=660, A=[[.32, .08, .00], [.12, .28, .04], [.00, .18, .30]], c=[2, 5, 3.5], g=[.55, .65, .6],
                          m=[.011, .009, .010], depth=[6, 5, 6], skew=[.2, -.3, .4], outage_frac=.06),
    "dev/dataset_2": dict(seed=42, lev_sd=0.55, dwell=840, A=[[.45, .05, .05], [.08, .38, .08], [.08, .05, .42]], c=[1.2, 4, 7], g=[.45, .6, .8],
                          m=[.006, .007, .006], depth=[3, 4, 4], skew=[.6, 0, .2], outage_frac=.08),
    "dev/dataset_3": dict(seed=43, lev_sd=0.65, dwell=540, A=[[.25, .20, .00], [.00, .05, .00], [.15, .10, .22]], c=[3, 2, 5], g=[.6, .5, .7],
                          m=[.010, .014, .009], depth=[5, 7, 4], skew=[0, -.4, .5], outage_frac=.11),
    # hidden grading datasets (verifier image only)
    "hidden/dataset_1": dict(seed=501, lev_sd=0.6, dwell=780, A=[[.30, .06, .10], [.12, .28, .00], [.04, .16, .26]], c=[2.5, 5, 3], g=[.5, .7, .6],
                             m=[.009, .008, .010], depth=[6, 4, 5], skew=[.3, -.2, 0], outage_frac=.06),
    "hidden/dataset_2": dict(seed=502, lev_sd=0.65, dwell=450, A=[[.55, .06, .00], [.06, .48, .05], [.00, .06, .52]], c=[1, 3, 8], g=[.4, .6, .8],
                             m=[.005, .006, .005], depth=[4, 5, 6], skew=[0, .5, -.5], outage_frac=.05),
    "hidden/dataset_3": dict(seed=503, lev_sd=0.6, dwell=960, A=[[.28, .16, .00], [.18, .33, .00], [.00, .00, .00]], c=[4, 2, 6], g=[.55, .45, .7],
                             m=[.008, .007, .015], depth=[5, 5, 8], skew=[0, 0, .4], outage_frac=.08),
    "hidden/dataset_4": dict(seed=504, lev_sd=0.55, dwell=600, A=[[.16, .00, .06], [.06, .14, .00], [.00, .06, .18]], c=[3, 2, 5], g=[.6, .5, .7],
                             m=[.020, .017, .022], depth=[7, 6, 8], skew=[.5, 0, -.4], outage_frac=.06),
    "hidden/dataset_5": dict(seed=505, lev_sd=0.6, dwell=1140, A=[[.28, .12, .00], [.10, .26, .10], [.00, .14, .28]], c=[6, 1.5, 3], g=[.8, .45, .6],
                             m=[.010, .009, .008], depth=[3, 4, 3], skew=[.9, .8, .7], outage_frac=.14),
    "hidden/dataset_6": dict(seed=506, lev_sd=0.7, dwell=420, A=[[.06, .38, .00], [.00, .06, .40], [.38, .00, .06]], c=[1.5, 4, 10], g=[.45, .65, .9],
                             m=[.010, .010, .010], depth=[6, 6, 6], skew=[0, 0, 0], outage_frac=.07),
}


L_CUT = 600.0   # kernel support (ms): every evoked spike occurs within 600 ms of its parent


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
    """Non-overlapping artifact windows (0.6-2.4 s) inside trials, totalling ~frac of trial time."""
    target = frac * N_DAYS * SESSION
    out, total = [], 0.0
    while total < target:
        d = int(rng.integers(N_DAYS))
        ln = float(rng.uniform(600, 2400))
        st = float(rng.uniform(300, SESSION - ln - 300))
        a, b = d * DAY + OPEN + st, d * DAY + OPEN + st + ln
        if any(not (b + 120 < a2 or a - 120 > b2) for a2, b2 in out):
            continue
        out.append((a, b)); total += ln
    return sorted(out)


def level_paths(rng, sd, dwell):
    """Excitability level of every (trial, channel): state start times (offsets from the trial start,
    the first is 0) and the level of each state (lognormal, mean 1)."""
    paths = {}
    for d in range(N_DAYS):
        for i in range(D):
            ts = [0.0]
            while True:
                t = ts[-1] + rng.exponential(dwell)
                if t >= SESSION:
                    break
                ts.append(t)
            lv = np.exp(sd * rng.normal(0.0, 1.0, len(ts)) - 0.5 * sd * sd)
            paths[d, i] = (np.asarray(ts), lv)
    return paths


def simulate(spec, rng):
    A = np.asarray(spec["A"], float)
    m = np.asarray(spec["m"], float); depth = spec["depth"]; skew = spec["skew"]
    paths = level_paths(rng, spec["lev_sd"], spec["dwell"])
    times, types, trig = [], [], []
    for d in range(N_DAYS):
        t0 = d * DAY + OPEN
        for i in range(D):
            ts, lv = paths[d, i]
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
    return dict(times=times[rec], types=types[rec], trig=trig[rec], outages=outages, n_regimes=n_regimes,
                n_total=int(len(times)), n_unrecorded=int((~rec).sum()))


def truth_record(spec, sim):
    A = np.asarray(spec["A"], float)
    f = [float(sim["trig"][sim["types"] == i].mean()) for i in range(D)]
    return {
        "branching_matrix": A.tolist(),
        "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A)))),
        "endogenous_fraction": f,
        "kernel": {"family": "truncated Lomax on [0, 600] ms", "c": spec["c"], "gamma": spec["g"],
                   "mean_delay_ms": [kernel_mean_delay(c, g) for c, g in zip(spec["c"], spec["g"])]},
        "baseline_mean_rate": spec["m"], "shape_depth": spec["depth"], "shape_skew": spec["skew"],
        "level_process": "Markov jump: fresh lognormal draw at each trial start and at Poisson switch times",
        "level_sd": spec["lev_sd"], "level_mean_dwell_ms": spec["dwell"], "n_regimes": sim["n_regimes"],
        "n_recorded": int(len(sim["times"])), "n_recorded_by_type": np.bincount(sim["types"], minlength=D).tolist(),
        "n_unrecorded": sim["n_unrecorded"], "artifact_frac": spec["outage_frac"], "seed": spec["seed"],
    }


def write_dataset(folder, sim, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}trials.csv", "w", newline="\n") as fh:
        fh.write("trial,start,end\n")
        for d in range(N_DAYS):
            fh.write(f"{d},{d * DAY + OPEN:.3f},{d * DAY + OPEN + SESSION:.3f}\n")
    with open(folder / f"{prefix}artifacts.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        for a, b in sim["outages"]:
            fh.write(f"{a:.3f},{b:.3f}\n")
    with open(folder / f"{prefix}spikes.csv", "w", newline="\n") as fh:
        fh.write("time,channel\n")
        for t, c in zip(sim["times"], sim["types"]):
            fh.write(f"{t:.3f},{c}\n")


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

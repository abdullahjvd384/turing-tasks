"""Synthetic micro-stop generator for line-stop-cascades.

Generative model (per dataset, D = 3 stations of one production line, 20 shifts):

  lambda_i(t) = 1{t in a shift} * [ mu_i(t) + sum_j sum_{t_k^j < t} A[i, j] * g_j(t - t_k^j) ]

  * g_j: delay density of the follow-on stops on any station caused by a stop on station j
      (blocking and starving propagate through the buffers), a truncated power law (Lomax)
      g_j(s) proportional to (1 + s / c_j)^(-(1 + gamma_j)) on 0 <= s <= 600 s: most follow-on
      stops come within seconds (c_j = 3-30 s), with a heavy tail out to 10 minutes.
  * shifts: shift d starts at d*86400 + 34200 s and ends 23400 s later (6.5 h); the line is idle
    between shifts and no stop causes another across the idle period
  * mu_i(t) = L(t) * m[i] * s_i(tau), tau = time since the shift start, with the shift profile
      s_i(tau) = (1 + depth_i x^2 + skew_i x) / (1 + depth_i / 3),  x = 2 tau / 23400 - 1
    (mean 1 over the shift: start-up and run-down raise the fresh-stop rate; the PROFILE is identical
    in every shift) and a LINE-CONDITION LEVEL L(t), one path per shift shared by all three stations
    (the condition of the incoming containers, which all three stations handle): a hidden Markov jump process. A level is drawn at
    every shift start and again at the times of a Poisson process with mean spacing `dwell` seconds
    (4.7-8.5 min by dataset, the time a pallet of containers lasts at the line's speed), each time independently from a lognormal distribution with mean 1 and
    log-standard-deviation lev_sd 1.1. Condition regimes therefore persist for
    minutes, move all stations together, and their boundaries are not observed. The instruction
    states that the level is random, shared by the stations, varies within shifts, is not
    influenced by the stops, has a standard deviation at most 1.6 times its mean and a one-minute
    correlation of at least 0.8; the form of the process (persistent regimes) has to be found in
    the data.
  * outages: intervals inside shifts where the data logger is down: stops still happen (and still
    cause follow-on stops) but are not recorded

The scored quantities are functions of the generating A and of the mean fresh-stop rates m (the
level has mean 1 and the profile has mean 1, so m[i] is the mean fresh-stop rate of station i):
  cascade_size[j]   = sum_i [(I - A)^-1]_ij - 1
  load_reduction[j] = 1 - 1^T (I - A_(j))^-1 m / 1^T (I - A)^-1 m,  A_(j) = A with column j zeroed
They are computed analytically from the parameters below (truth_record), never estimated.

Simulation uses the cluster (branching) representation, so every event carries a flag saying
whether it is a background (immigrant) or a triggered event. The ground-truth endogenous
fraction is the realised share of triggered events among the *recorded* events of each station.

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
# c, g: Lomax scale (s) and tail exponent of the follow-on delay density of each causing station.
# lev_sd: log-standard-deviation of the shared line-condition level; dwell: mean regime length (s).
# m: mean fresh-stop rate (stops per second); outage_frac: share of shift time with the logger down.
SPECS = {
    # development datasets (shipped to the agent, truth NOT shipped)
    "dev/dataset_1": dict(seed=811, lev_sd=1.1, dwell=320, A=[[.30, .04, .02], [.18, .26, .04], [.06, .20, .24]], c=[7.5, 12, 18], g=[.5, .65, .8],
                          m=[0.005, 0.004, 0.0045], depth=[5, 6, 4], skew=[.3, 0, -.3], outage_frac=.06),
    "dev/dataset_2": dict(seed=812, lev_sd=1.1, dwell=280, A=[[.24, .06, .00], [.22, .38, .04], [.04, .16, .34]], c=[9, 4.5, 16.5], g=[.6, .45, .7],
                          m=[0.0045, 0.003, 0.004], depth=[4, 7, 5], skew=[0, .6, .2], outage_frac=.09),
    "dev/dataset_3": dict(seed=813, lev_sd=1.1, dwell=460, A=[[.36, .00, .04], [.12, .06, .00], [.10, .08, .30]], c=[3, 9, 13.5], g=[.4, .7, .6],
                          m=[0.004, 0.0065, 0.0045], depth=[6, 3, 7], skew=[-.4, .3, 0], outage_frac=.11),
    # hidden grading datasets (verifier image only)
    "hidden/dataset_1": dict(seed=801, lev_sd=1.1, dwell=300, A=[[.28, .05, .04], [.16, .30, .05], [.08, .14, .24]], c=[6, 10.5, 21], g=[.5, .6, .85],
                             m=[0.0045, 0.0045, 0.004], depth=[5, 5, 6], skew=[0, .4, -.2], outage_frac=.07),
    "hidden/dataset_2": dict(seed=802, lev_sd=1.1, dwell=280, A=[[.48, .04, .00], [.14, .42, .04], [.02, .12, .44]], c=[4.5, 7.5, 18], g=[.45, .55, .75],
                             m=[0.0025, 0.003, 0.003], depth=[4, 6, 5], skew=[.5, 0, -.5], outage_frac=.05),
    "hidden/dataset_3": dict(seed=803, lev_sd=1.1, dwell=400, A=[[.26, .06, .00], [.20, .30, .00], [.00, .00, .00]], c=[9, 6, 15], g=[.6, .5, .7],
                             m=[0.004, 0.0035, 0.007], depth=[5, 5, 8], skew=[0, 0, .4], outage_frac=.08),
    "hidden/dataset_4": dict(seed=804, lev_sd=1.1, dwell=350, A=[[.18, .00, .04], [.08, .16, .00], [.02, .08, .14]], c=[12, 6, 9], g=[.65, .5, .6],
                             m=[0.0095, 0.0085, 0.0105], depth=[7, 6, 8], skew=[.5, 0, -.4], outage_frac=.06),
    "hidden/dataset_5": dict(seed=805, lev_sd=1.1, dwell=510, A=[[.30, .04, .06], [.14, .26, .06], [.06, .14, .28]], c=[15, 4.5, 7.5], g=[.75, .45, .55],
                             m=[0.005, 0.0045, 0.004], depth=[3, 4, 3], skew=[.9, .8, .7], outage_frac=.14),
    "hidden/dataset_6": dict(seed=806, lev_sd=1.1, dwell=280, A=[[.06, .00, .36], [.38, .06, .00], [.00, .40, .06]], c=[4.5, 15, 27], g=[.45, .7, .9],
                             m=[0.005, 0.005, 0.005], depth=[6, 6, 6], skew=[0, 0, 0], outage_frac=.07),
}


def cascade_quantities(A, m):
    """cascade_size and load_reduction from the generating A and fresh-stop rates m (see above)."""
    A = np.asarray(A, float); m = np.asarray(m, float); I = np.eye(D)
    M = np.linalg.inv(I - A)
    total = float(np.sum(M @ m))
    kappa = M.sum(axis=0) - 1.0
    red = []
    for j in range(D):
        Aj = A.copy(); Aj[:, j] = 0.0
        red.append(1.0 - float(np.sum(np.linalg.solve(I - Aj, m))) / total)
    return kappa.tolist(), red


L_CUT = 600.0   # kernel support: every child occurs within 10 minutes of its parent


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
    """Non-overlapping outages (10-40 min) inside sessions, totalling ~frac of session time."""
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
    """Line-condition level of every shift, shared by all stations: regime start times
    (offsets from the open, the first is 0) and the level of each regime (lognormal, mean 1)."""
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
    return dict(times=times[rec], types=types[rec], trig=trig[rec], outages=outages, n_regimes=n_regimes,
                n_total=int(len(times)), n_unrecorded=int((~rec).sum()))


def truth_record(spec, sim):
    A = np.asarray(spec["A"], float)
    f = [float(sim["trig"][sim["types"] == i].mean()) for i in range(D)]
    kappa, red = cascade_quantities(A, spec["m"])
    return {
        "cascade_size": kappa,
        "load_reduction": red,
        "branching_matrix": A.tolist(),
        "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A)))),
        "endogenous_fraction": f,
        "kernel": {"family": "truncated Lomax on [0, 600] s", "c": spec["c"], "gamma": spec["g"],
                   "mean_delay_s": [kernel_mean_delay(c, g) for c, g in zip(spec["c"], spec["g"])]},
        "baseline_mean_rate": spec["m"], "shape_depth": spec["depth"], "shape_skew": spec["skew"],
        "level_process": "shared Markov jump common to all stations: fresh lognormal draw at each shift start and at Poisson switch times",
        "level_sd": spec["lev_sd"], "level_mean_dwell_s": spec["dwell"], "n_regimes": sim["n_regimes"],
        "n_recorded": int(len(sim["times"])), "n_recorded_by_type": np.bincount(sim["types"], minlength=D).tolist(),
        "n_unrecorded": sim["n_unrecorded"], "outage_frac": spec["outage_frac"], "seed": spec["seed"],
    }


def write_dataset(folder, sim, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}shifts.csv", "w", newline="\n") as fh:
        fh.write("shift,start,end\n")
        for d in range(N_DAYS):
            fh.write(f"{d},{d * DAY + OPEN:.3f},{d * DAY + OPEN + SESSION:.3f}\n")
    with open(folder / f"{prefix}outages.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        for a, b in sim["outages"]:
            fh.write(f"{a:.3f},{b:.3f}\n")
    with open(folder / f"{prefix}stops.csv", "w", newline="\n") as fh:
        fh.write("time,station\n")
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

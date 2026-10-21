"""Synthetic kernel-log generator for backup-window-rate-limited-kernel-errors.

Generative model (per dataset, D = 3 kernel error types of one storage cluster during its nightly backup
window, 30 nights):

  lambda_i(t) = 1{t in a backup window} * [ mu_i(t) + sum_j sum_{t_k^j < t} A[i, j] * g(t - t_k^j) ]

  * types: 0 = disk I/O errors, 1 = filesystem errors, 2 = network link resets
  * the sum runs over EVERY error that occurred, logged or not
  * g: delay density of the errors triggered by an error, the SAME for every pair of types, a truncated
      power law (Lomax) g(s) proportional to (1 + s / c)^(-(1 + gamma)) on 0 <= s <= 600 s
      (stated: 3 <= c <= 30 s, 0.4 <= gamma <= 0.9; data c = 4-10 s, gamma = 0.45-0.65): a failing disk
      corrupts filesystem metadata, filesystem errors trigger retried I/O, a link reset stalls networked
      block devices; knock-on errors mostly follow within seconds to a minute, with a heavy tail to 10 min.
  * backup windows: night d runs from d*86400 + 3600 s (01:00) for 28800 s (to 09:00); outside the backup
      window the cluster is not under backup load and no error is modelled, so nothing carries over
  * mu_i(t) = L(t) * m[i] * s_i(tau), tau = time since the window start, with the nightly profile
      s_i(tau) = (1 + depth_i x^2 + skew_i x) / (1 + depth_i / 3),  x = 2 tau / 28800 - 1
    (mean 1 over the window; identical every night) and a BACKUP-LOAD LEVEL L(t), one path per
    night shared by all three types, mean 1. Its FORM differs between datasets (`lev_form`), so the
    graded suite exercises more than one member of the stated class:
      - "jump": a Markov jump process. A level is drawn at every window start and again at the times
        of a Poisson process with mean spacing `dwell` seconds, each time independently from a
        lognormal distribution with mean 1 and log-standard-deviation `lev_sd` (backup jobs starting,
        deduplication passes and rebalancing move the load abruptly);
      - "ou": a continuous log-Ornstein-Uhlenbeck diffusion without jumps: log L is a stationary
        Gaussian process with standard deviation `lev_sd`, correlation exp(-|h| / tau) and mean
        -lev_sd^2 / 2, started from its stationary law at every window start (evaluated every 5 s);
      - "semi": a semi-Markov process on a few discrete load values `vals` (scaled to mean 1): a value
        is drawn from the probabilities `probs` at the window start and again at every renewal, and
        the times between renewals are gamma distributed with shape `shape` and mean `dwell` seconds.
    The instruction states that the level is random, shared, exogenous, independent across nights,
    behaves the same in every night within a dataset, has a standard deviation at most 1.6 times its
    mean and a one-minute correlation of at least 0.8 (every form here satisfies both with margin; see
    level_facts()); its form is not stated and may differ between datasets.
  * outages: whole-minute intervals inside windows where the log shipper is down: errors still happen
      (and still trigger errors) but none is logged or counted
  * RATE-LIMITED LOGGING with suppression counts: one rate limiter is shared by the three types (one
      kernel log source). The window is cut into consecutive intervals of W seconds from its start
      (ratelimit.csv `interval`, 30 or 60 s; outages start and end on whole minutes, so every interval is
      entirely inside or outside an outage). Of the errors that occur in one interval outside outages,
      the first K (ratelimit.csv `burst`, 2-4) of any type are logged with their time and type; the rest
      are suppressed, and only their total number is logged for the interval (suppressed.csv: start,
      end, count; intervals without suppression are not listed). Suppressed errors are real events: they
      still trigger later errors of every type. Suppression is concentrated in bursts and high-level
      periods, and the type mix of a burst is set by the cascade (the matrix A), not by the dataset's
      overall mix.

Simulation uses the cluster (branching) representation, so every error carries a flag saying whether it
is a background (immigrant) or a triggered error, and the index of its parent. The ground-truth
endogenous fraction of type i is the realised share of triggered errors among the LOGGED errors of
type i (their parent may be logged, suppressed or in an outage).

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
N_DAYS = 30
DAY = 86400.0
OPEN = 3600.0
SESSION = 28800.0

# ----------------------------------------------------------------------------- parameter specs
# c, g: Lomax scale (s) and tail exponent of the delay density, shared by every triggering type.
# lev_form: form of the shared load level ("jump", "ou", "semi"; see the docstring) with its parameters:
#   jump: lev_sd (log-sd of each draw), dwell (mean regime length, s); ou: lev_sd (log-sd), tau (correlation
#   time, s); semi: vals / probs (load values and their draw probabilities), dwell (mean renewal spacing, s), shape.
# m: mean background rate (errors per second); outage_frac: share of window time with the collector down.
# W, K: rate-limiter interval (s) and burst (errors logged per interval, all types together).
SPECS = {
    # development datasets (shipped to the agent, truth NOT shipped)
    "dev/dataset_1": dict(seed=7401, lev_form="jump", lev_sd=1.1, dwell=350, A=[[.34, .10, .06], [.20, .28, .04], [.06, .12, .30]], c=6, g=.5,
                          m=[0.0042, 0.0038, 0.0034], depth=[5, 6, 4], skew=[.3, 0, -.3], outage_frac=.06, W=60, K=3),
    "dev/dataset_2": dict(seed=7402, lev_form="ou", lev_sd=1.05, tau=700, A=[[.26, .20, .00], [.06, .40, .10], [.22, .04, .24]], c=5, g=.55,
                          m=[0.0037, 0.0029, 0.0037], depth=[4, 7, 5], skew=[0, .6, .2], outage_frac=.09, W=30, K=2),
    "dev/dataset_3": dict(seed=7403, lev_form="semi", vals=[.1, .5, 1.5, 5.0], probs=[.3, .35, .25, .1], dwell=420, shape=4, A=[[.38, .04, .16], [.04, .14, .00], [.12, .08, .32]], c=8, g=.6,
                          m=[0.0037, 0.0046, 0.0037], depth=[6, 3, 7], skew=[-.4, .3, 0], outage_frac=.11, W=60, K=4),
    # hidden grading datasets (verifier image only)
    "hidden/dataset_1": dict(seed=7411, lev_form="ou", lev_sd=1.05, tau=800, A=[[.40, .08, .06], [.26, .22, .00], [.06, .10, .30]], c=4.5, g=.5,
                             m=[0.0037, 0.0035, 0.0035], depth=[5, 5, 6], skew=[0, .4, -.2], outage_frac=.07, W=60, K=3),
    "hidden/dataset_2": dict(seed=7412, lev_form="jump", lev_sd=1.1, dwell=280, A=[[.10, .00, .08], [.06, .55, .10], [.26, .00, .12]], c=4, g=.45,
                             m=[0.0032, 0.0035, 0.0032], depth=[4, 6, 5], skew=[.5, 0, -.5], outage_frac=.05, W=30, K=2),
    "hidden/dataset_3": dict(seed=7413, lev_form="jump", lev_sd=1.1, dwell=400, A=[[.40, .00, .18], [.00, .10, .00], [.10, .06, .38]], c=10, g=.65,
                             m=[0.0035, 0.0040, 0.0035], depth=[5, 5, 8], skew=[0, 0, .4], outage_frac=.08, W=60, K=3),
    "hidden/dataset_4": dict(seed=7414, lev_form="semi", vals=[.1, .5, 1.5, 5.0], probs=[.3, .35, .25, .1], dwell=350, shape=3, A=[[.08, .22, .06], [.10, .50, .00], [.00, .10, .14]], c=5, g=.5,
                             m=[0.0045, 0.0038, 0.0042], depth=[7, 6, 8], skew=[.5, 0, -.4], outage_frac=.06, W=60, K=4),
    "hidden/dataset_5": dict(seed=7415, lev_form="semi", vals=[.3, 1.0, 3.0], probs=[.4, .4, .2], dwell=480, shape=5, A=[[.30, .08, .10], [.18, .30, .10], [.18, .06, .30]], c=8, g=.6,
                             m=[0.0037, 0.0034, 0.0032], depth=[3, 4, 3], skew=[.9, .8, .7], outage_frac=.09, W=60, K=3),
    "hidden/dataset_6": dict(seed=7416, lev_form="ou", lev_sd=1.0, tau=600, A=[[.50, .10, .06], [.10, .05, .00], [.06, .04, .12]], c=4, g=.45,
                             m=[0.0040, 0.0040, 0.0040], depth=[6, 6, 6], skew=[0, 0, 0], outage_frac=.07, W=60, K=3),
}


L_CUT = 600.0   # kernel support: every triggered error occurs within 10 minutes of its parent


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
    """Non-overlapping outages of 10-40 whole minutes inside windows, starting on whole minutes,
    totalling about frac of the window time."""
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


OU_STEP = 5.0   # the log-OU level is evaluated every 5 s (piecewise constant between evaluations)


def level_paths(rng, spec):
    """Shared load level of every night as a piecewise-constant path: piece start times (offsets from
    the window start, the first is 0) and the level of each piece (mean 1)."""
    form = spec["lev_form"]
    paths = {}
    for d in range(N_DAYS):
        if form == "jump":
            sd = spec["lev_sd"]
            ts = [0.0]
            while True:
                t = ts[-1] + rng.exponential(spec["dwell"])
                if t >= SESSION:
                    break
                ts.append(t)
            lv = np.exp(sd * rng.normal(0.0, 1.0, len(ts)) - 0.5 * sd * sd)
        elif form == "ou":
            sd = spec["lev_sd"]
            ts = np.arange(0.0, SESSION, OU_STEP)
            rho = np.exp(-OU_STEP / spec["tau"])
            z = rng.normal(0.0, 1.0, len(ts))
            x = np.empty(len(ts)); x[0] = sd * z[0]
            for k in range(1, len(ts)):
                x[k] = rho * x[k - 1] + sd * np.sqrt(1.0 - rho * rho) * z[k]
            lv = np.exp(x - 0.5 * sd * sd)
        elif form == "semi":
            vals = np.asarray(spec["vals"], float); probs = np.asarray(spec["probs"], float)
            vals = vals / float(np.sum(vals * probs))
            k, mean = spec["shape"], spec["dwell"]
            ts = [0.0]
            while True:
                t = ts[-1] + rng.gamma(k, mean / k)
                if t >= SESSION:
                    break
                ts.append(t)
            lv = vals[rng.choice(len(vals), size=len(ts), p=probs)]
        else:
            raise ValueError(form)
        paths[d] = (np.asarray(ts, float), np.asarray(lv, float))
    return paths


def level_facts(spec):
    """Standard deviation / mean of the level and the correlation of its values one minute apart
    (exact for "jump" and "ou"; for "semi" the probability of no renewal within a minute from a
    stationary time, a lower bound because a renewal can redraw the same value)."""
    form = spec["lev_form"]
    if form == "jump":
        s2 = spec["lev_sd"] ** 2
        return float(np.sqrt(np.exp(s2) - 1.0)), float(np.exp(-60.0 / spec["dwell"]))
    if form == "ou":
        s2 = spec["lev_sd"] ** 2
        r = np.exp(-60.0 / spec["tau"])
        return float(np.sqrt(np.exp(s2) - 1.0)), float((np.exp(s2 * r) - 1.0) / (np.exp(s2) - 1.0))
    vals = np.asarray(spec["vals"], float); probs = np.asarray(spec["probs"], float)
    vals = vals / float(np.sum(vals * probs))
    ratio = float(np.sqrt(np.sum(probs * vals ** 2) - 1.0))
    from scipy.stats import gamma
    k, mean = spec["shape"], spec["dwell"]
    u = np.linspace(60.0, 60.0 + 40.0 * mean, 400001)
    surv = gamma.sf(u, k, scale=mean / k)
    integrate = getattr(np, "trapezoid", None) or np.trapz
    return ratio, float(integrate(surv, u) / mean)


def simulate(spec, rng):
    A = np.asarray(spec["A"], float)
    m = np.asarray(spec["m"], float); depth = spec["depth"]; skew = spec["skew"]
    paths = level_paths(rng, spec)
    times, types, parent = [], [], []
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
                times.append(t0 + x); types.append(i); parent.append(-1)
    frontier = list(range(len(times)))
    while frontier:
        nxt = []
        for k in frontier:
            j, tk = types[k], times[k]
            close = np.floor(tk / DAY) * DAY + OPEN + SESSION
            for i in range(D):
                nc = rng.poisson(A[i, j])
                if nc:
                    for dl in lomax_delays(rng, spec["c"], spec["g"], nc):
                        tc = tk + dl
                        if tc < close:
                            times.append(tc); types.append(i); parent.append(k); nxt.append(len(times) - 1)
        frontier = nxt
    times = np.round(np.asarray(times), 3); types = np.asarray(types); parent = np.asarray(parent)
    order = np.lexsort((types, times))
    inv = np.empty_like(order); inv[order] = np.arange(len(order))
    times, types = times[order], types[order]
    parent = np.where(parent[order] >= 0, inv[np.maximum(parent[order], 0)], -1)
    trig = parent >= 0
    outages = make_outages(rng, spec["outage_frac"])
    in_rec = np.ones(len(times), bool)
    for a, b in outages:
        in_rec &= ~((times >= a) & (times < b))
    # rate-limited logging: ONE limiter shared by the three types (one source of kernel messages), with fixed
    # intervals of W seconds aligned on the window start; of the errors that reach the logger (outside
    # outages) in one interval, the first K (of any type) are logged with their times and types, the rest
    # are suppressed and only their total number is logged for that interval (no times, no types)
    W = float(spec["W"]); K = int(spec["K"])
    sess = np.floor(times / DAY).astype(np.int64)
    cell = np.floor((times - (sess * DAY + OPEN)) / W).astype(np.int64)
    rec = np.zeros(len(times), bool)
    supp_rows = []
    idx = np.flatnonzero(in_rec)                               # already time-sorted
    key = sess[idx] * 100000 + cell[idx]
    starts = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    ends = np.r_[starts[1:], len(idx)]
    for a, b in zip(starts, ends):
        rec[idx[a:a + K]] = True
        if b - a > K:
            d0, k0 = int(sess[idx[a]]), int(cell[idx[a]])
            st = d0 * DAY + OPEN + k0 * W
            supp_rows.append((st, st + W, int(b - a - K)))
    suppressed = in_rec & ~rec
    n_regimes = int(sum(len(v[0]) for v in paths.values()))
    return dict(times=times, types=types, trig=trig, parent=parent, rec=rec, suppressed=suppressed,
                supp_rows=supp_rows, outages=outages, n_regimes=n_regimes, W=W, K=K)


def truth_record(spec, sim):
    A = np.asarray(spec["A"], float)
    rec, typ, par = sim["rec"], sim["types"], sim["parent"]
    f = [float(sim["trig"][rec & (typ == i)].mean()) for i in range(D)]
    unl_parent = rec & (par >= 0) & ~rec[np.maximum(par, 0)]
    return {
        "branching_matrix": A.tolist(),
        "spectral_radius": round(float(np.max(np.abs(np.linalg.eigvals(A)))), 10),
        "endogenous_fraction": f,
        "kernel": {"family": "truncated Lomax on [0, 600] s", "c": spec["c"], "gamma": spec["g"],
                   "mean_delay_s": kernel_mean_delay(spec["c"], spec["g"]), "shared_by_all_types": True},
        "baseline_mean_rate": spec["m"], "shape_depth": spec["depth"], "shape_skew": spec["skew"],
        "level_form": spec["lev_form"],
        "level_params": {k: spec[k] for k in ("lev_sd", "dwell", "tau", "vals", "probs", "shape") if k in spec},
        "level_sd_over_mean_and_1min_corr": list(level_facts(spec)), "n_level_pieces": sim["n_regimes"],
        "ratelimit_interval_s": spec["W"], "ratelimit_burst": int(spec["K"]),
        "n_logged": int(rec.sum()), "n_logged_by_type": np.bincount(typ[rec], minlength=D).tolist(),
        "n_occurred": int(len(typ)),
        "n_suppressed": int(sim["suppressed"].sum()), "n_suppressed_by_type": np.bincount(typ[sim["suppressed"]], minlength=D).tolist(),
        "n_suppressed_intervals": len(sim["supp_rows"]),
        "n_logged_with_unlogged_parent": int(unl_parent.sum()),
        "n_in_outages": int((~rec & ~sim["suppressed"]).sum()), "outage_frac": spec["outage_frac"], "seed": spec["seed"],
    }


def write_dataset(folder, sim, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    rec = sim["rec"]
    t, c = sim["times"][rec], sim["types"][rec]
    with open(folder / f"{prefix}nights.csv", "w", newline="\n") as fh:
        fh.write("night,start,end\n")
        for d in range(N_DAYS):
            fh.write(f"{d},{d * DAY + OPEN:.3f},{d * DAY + OPEN + SESSION:.3f}\n")
    with open(folder / f"{prefix}outages.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        for a, b in sim["outages"]:
            fh.write(f"{a:.3f},{b:.3f}\n")
    with open(folder / f"{prefix}ratelimit.csv", "w", newline="\n") as fh:
        fh.write("interval,burst\n")
        fh.write(f"{sim['W']:.0f},{int(sim['K'])}\n")
    with open(folder / f"{prefix}suppressed.csv", "w", newline="\n") as fh:
        fh.write("start,end,count\n")
        for a, b, n in sim["supp_rows"]:
            fh.write(f"{a:.3f},{b:.3f},{n}\n")
    with open(folder / f"{prefix}errors.csv", "w", newline="\n") as fh:
        fh.write("time,type\n")
        for x, y in zip(t, c):
            fh.write(f"{x:.3f},{y}\n")


def main(task_dir, dev_truth_path=None, only=None):
    task_dir = Path(task_dir)
    hidden_truth, dev_truth = {}, {}
    for name, spec in SPECS.items():
        if only and name not in only:
            continue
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
        print(f"{name:18s} logged={rec['n_logged']:6d} occurred={rec['n_occurred']:6d} supp={rec['n_suppressed']:6d} cells={rec['n_suppressed_intervals']:5d} "
              f"unl_parent={rec['n_logged_with_unlogged_parent']:5d} outage={rec['n_in_outages']:5d} "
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

"""Synthetic batch-plant alarm generator for batch-plant-alarm-lockout-cascades.

Generative model (per dataset, D = 3 alarm types of one batch plant's control system, 30 production shifts):

  lambda_i(t) = 1{t in a shift} * [ mu_i(t) + sum_j sum_{t_k^j < t} A[i, j] * g(t - t_k^j) ]

  * types: 0 = reactor temperature alarms, 1 = agitator and transfer-pump alarms, 2 = vent and pressure alarms
  * the sum runs over EVERY alarm that occurred, recorded or not
  * g: delay density of the alarms triggered by an alarm, the SAME for every pair of types, a truncated
      power law (Lomax) g(s) proportional to (1 + s / c)^(-(1 + gamma)) on 0 <= s <= 600 s
      (stated: 3 <= c <= 30 s, 0.4 <= gamma <= 0.9; data c = 4-12 s, gamma = 0.45-0.7): a temperature excursion makes the operator change agitation
      and dosing, a stalled pump starves the jacket and the reactor runs hot, a pressure rise trips the
      vent and the transfer; knock-on alarms mostly follow within seconds to a minute, with a heavy tail
      out to 10 minutes.
  * shifts: day d runs from d*86400 + 21600 s (06:00) for 28800 s (to 14:00); the plant is shut down
      and cleaned between shifts, so nothing happens outside shifts and nothing carries over
  * mu_i(t) = L(t) * m[i] * s_i(tau), tau = time since the shift start, with the daily profile
      s_i(tau) = (1 + depth_i x^2 + skew_i x) / (1 + depth_i / 3),  x = 2 tau / 28800 - 1
    (mean 1 over the shift; identical every day) and a PROCESS-DISTURBANCE LEVEL L(t), one path per
    shift shared by all three types: a hidden Markov jump process. A level is drawn at every shift start
    and again at the times of a Poisson process with mean spacing `dwell` seconds, each time
    independently from a lognormal distribution with mean 1 and log-standard-deviation 1.1 (raw-material
    lots, utility upsets and manual operations move the disturbance level abruptly). The instruction
    states that the level is random, shared, exogenous, independent across shifts, has a standard
    deviation at most 1.6 times its mean and a one-minute correlation of at least 0.8
    (exp(-60 / dwell) >= 0.8 here); its form (persistent jump regimes) is not stated.
  * outages: whole-minute intervals inside shifts where the alarm historian is down: alarms still
      happen (and still trigger alarms) but are not recorded
  * RE-ANNUNCIATION LOCKOUT (non-paralysable dead time per type): once an alarm of type i has been
      recorded, the alarm system suppresses every further alarm of type i for lockout_i seconds
      (lockouts.csv, 15-40 s by type and dataset; 15-25 s for the types with strong self-excitation): an alarm of type i at time t is recorded if and only
      if t is in a shift and outside every outage and no other alarm of type i was recorded at a time in
      (t - lockout_i, t] (i.e. at least lockout_i seconds after the last recorded type-i alarm).
      Suppressed alarms are not recorded and do not extend the lockout, but they are real process
      events: they still trigger later alarms of every type. Alarms of other types are not affected.

Simulation uses the cluster (branching) representation, so every alarm carries a flag saying whether it
is a background (immigrant) or a triggered alarm, and the index of its parent. The ground-truth
endogenous fraction of type i is the realised share of triggered alarms among the RECORDED alarms of
type i (their parent may be recorded, suppressed or in an outage).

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
OPEN = 21600.0
SESSION = 28800.0

# ----------------------------------------------------------------------------- parameter specs
# c, g: Lomax scale (s) and tail exponent of the delay density, shared by every triggering type.
# lev_sd: log-standard-deviation of the shared disturbance level; dwell: mean regime length (s).
# m: mean background rate (alarms per second); outage_frac: share of shift time with the historian down.
# lock: re-annunciation lockout of each type (s).
SPECS = {
    # development datasets (shipped to the agent, truth NOT shipped)
    "dev/dataset_1": dict(seed=7341, lev_sd=1.1, dwell=350, A=[[.30, .10, .06], [.22, .26, .04], [.06, .10, .32]], c=6, g=.5,
                          m=[0.0040, 0.0036, 0.0032], depth=[5, 6, 4], skew=[.3, 0, -.3], outage_frac=.06, lock=[20, 25, 15]),
    "dev/dataset_2": dict(seed=7342, lev_sd=1.1, dwell=280, A=[[.24, .20, .00], [.06, .38, .10], [.22, .04, .22]], c=5, g=.55,
                          m=[0.0036, 0.0026, 0.0032], depth=[4, 7, 5], skew=[0, .6, .2], outage_frac=.09, lock=[25, 15, 25]),
    "dev/dataset_3": dict(seed=7343, lev_sd=1.1, dwell=460, A=[[.36, .04, .16], [.04, .12, .00], [.12, .08, .30]], c=8, g=.6,
                          m=[0.0032, 0.0048, 0.0036], depth=[6, 3, 7], skew=[-.4, .3, 0], outage_frac=.11, lock=[15, 40, 20]),
    # hidden grading datasets (verifier image only)
    "hidden/dataset_1": dict(seed=7351, lev_sd=1.1, dwell=300, A=[[.34, .08, .06], [.26, .20, .00], [.06, .10, .30]], c=4.5, g=.5,
                             m=[0.0036, 0.0032, 0.0032], depth=[5, 5, 6], skew=[0, .4, -.2], outage_frac=.07, lock=[15, 30, 20]),
    "hidden/dataset_2": dict(seed=7352, lev_sd=1.1, dwell=280, A=[[.24, .00, .08], [.06, .36, .10], [.24, .00, .26]], c=4, g=.45,
                             m=[0.0030, 0.0030, 0.0030], depth=[4, 6, 5], skew=[.5, 0, -.5], outage_frac=.05, lock=[25, 15, 20]),
    "hidden/dataset_3": dict(seed=7353, lev_sd=1.1, dwell=400, A=[[.38, .00, .18], [.00, .10, .00], [.10, .06, .36]], c=10, g=.65,
                             m=[0.0032, 0.0044, 0.0032], depth=[5, 5, 8], skew=[0, 0, .4], outage_frac=.08, lock=[20, 40, 15]),
    "hidden/dataset_4": dict(seed=7354, lev_sd=1.1, dwell=350, A=[[.18, .20, .06], [.30, .14, .00], [.00, .10, .34]], c=5, g=.5,
                             m=[0.0048, 0.0036, 0.0044], depth=[7, 6, 8], skew=[.5, 0, -.4], outage_frac=.06, lock=[30, 40, 15]),
    "hidden/dataset_5": dict(seed=7355, lev_sd=1.1, dwell=510, A=[[.28, .08, .10], [.18, .28, .10], [.18, .06, .28]], c=12, g=.7,
                             m=[0.0040, 0.0036, 0.0032], depth=[3, 4, 3], skew=[.9, .8, .7], outage_frac=.13, lock=[20, 25, 20]),
    "hidden/dataset_6": dict(seed=7356, lev_sd=1.1, dwell=280, A=[[.22, .26, .06], [.28, .10, .00], [.06, .04, .38]], c=4, g=.45,
                             m=[0.0040, 0.0040, 0.0040], depth=[6, 6, 6], skew=[0, 0, 0], outage_frac=.07, lock=[25, 40, 15]),
}


L_CUT = 600.0   # kernel support: every triggered alarm occurs within 10 minutes of its parent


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
    """Shared disturbance level of every shift: regime start times (offsets from the shift start, the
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
    # re-annunciation lockout: non-paralysable dead time per type, started only by a recorded alarm
    lock = np.asarray(spec["lock"], float)
    rec = np.zeros(len(times), bool)
    last = np.full(D, -np.inf)
    for k in range(len(times)):
        if not in_rec[k]:
            continue
        i = types[k]
        if times[k] - last[i] >= lock[i]:
            rec[k] = True; last[i] = times[k]
    suppressed = in_rec & ~rec
    n_regimes = int(sum(len(v[0]) for v in paths.values()))
    return dict(times=times, types=types, trig=trig, parent=parent, rec=rec, suppressed=suppressed,
                outages=outages, n_regimes=n_regimes, lock=lock)


def truth_record(spec, sim):
    A = np.asarray(spec["A"], float)
    rec, typ, par = sim["rec"], sim["types"], sim["parent"]
    f = [float(sim["trig"][rec & (typ == i)].mean()) for i in range(D)]
    sup_parent = rec & (par >= 0) & sim["suppressed"][np.maximum(par, 0)]
    return {
        "branching_matrix": A.tolist(),
        "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A)))),
        "endogenous_fraction": f,
        "kernel": {"family": "truncated Lomax on [0, 600] s", "c": spec["c"], "gamma": spec["g"],
                   "mean_delay_s": kernel_mean_delay(spec["c"], spec["g"]), "shared_by_all_types": True},
        "baseline_mean_rate": spec["m"], "shape_depth": spec["depth"], "shape_skew": spec["skew"],
        "level_process": "shared Markov jump common to all types: fresh lognormal draw at each shift start and at Poisson switch times",
        "level_sd": spec["lev_sd"], "level_mean_dwell_s": spec["dwell"], "n_regimes": sim["n_regimes"],
        "lockout_s": spec["lock"],
        "n_recorded": int(rec.sum()), "n_recorded_by_type": np.bincount(typ[rec], minlength=D).tolist(),
        "n_suppressed": int(sim["suppressed"].sum()), "n_suppressed_by_type": np.bincount(typ[sim["suppressed"]], minlength=D).tolist(),
        "n_recorded_with_suppressed_parent": int(sup_parent.sum()),
        "n_in_outages": int((~rec & ~sim["suppressed"]).sum()), "outage_frac": spec["outage_frac"], "seed": spec["seed"],
    }


def write_dataset(folder, sim, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    rec = sim["rec"]
    t, c = sim["times"][rec], sim["types"][rec]
    with open(folder / f"{prefix}shifts.csv", "w", newline="\n") as fh:
        fh.write("shift,start,end\n")
        for d in range(N_DAYS):
            fh.write(f"{d},{d * DAY + OPEN:.3f},{d * DAY + OPEN + SESSION:.3f}\n")
    with open(folder / f"{prefix}outages.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        for a, b in sim["outages"]:
            fh.write(f"{a:.3f},{b:.3f}\n")
    with open(folder / f"{prefix}lockouts.csv", "w", newline="\n") as fh:
        fh.write("type,seconds\n")
        for i in range(D):
            fh.write(f"{i},{sim['lock'][i]:.3f}\n")
    with open(folder / f"{prefix}alarms.csv", "w", newline="\n") as fh:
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
        print(f"{name:18s} recorded={rec['n_recorded']:6d} suppressed={rec['n_suppressed']:5d} "
              f"sup_parent={rec['n_recorded_with_suppressed_parent']:5d} outage={rec['n_in_outages']:5d} "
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

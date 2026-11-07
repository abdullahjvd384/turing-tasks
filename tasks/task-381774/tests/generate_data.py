"""Synthetic passive-acoustic-monitoring call records for unrecorded-caller-cascades.

Generative model (per dataset, three calling species i = 0, 1, 2 at one autonomous recorder, a continuous
record of 30 days, call onset times in seconds from 00:00 of the first day, millisecond resolution):

  * Exogenous calls of species i (not evoked by an earlier call): a Cox process with intensity
        L_i(t) * m_i * s_i(hour of day),   s_i(h) = 1 + amp_i * cos(2 pi (h - peak_i) / 24)
    (the time-of-day shape has mean 1 and is the same every day) times a hidden ACTIVITY LEVEL L_i(t),
    mean 1, exogenous, independent between species. Its form differs between datasets:
      jump        Markov jump: a fresh log-normal level at the times of a Poisson process (mean spacing tau)
      logou       exp of a stationary Ornstein-Uhlenbeck process (correlation time tau), exact in continuous time:
                  the process is sampled at every candidate time of the thinning, so it has no grid and no steps
      semimarkov  semi-Markov: gamma(shape 3) regimes with mean tau, a fresh log-normal level per regime
    Every form satisfies corr(L_i(t), L_i(t + u)) >= 1 - u / 1200 for all u >= 0 (jump and semimarkov:
    corr = P(no switch in u) >= 1 - u / tau with tau >= 1500; logou: corr is convex in u with slope
    kappa(sigma) / tau at 0, kappa = sigma^2 e^{sigma^2} / (e^{sigma^2} - 1), and tau >= 1200 kappa).
    The jump and semi-Markov levels are simulated from three hours before the record so that they are stationary
    at time 0; the Ornstein-Uhlenbeck process starts from its stationary law at time 0.
  * Co-evoked calls: the stimulus behind every exogenous call (a passing predator, a sudden noise) evokes,
    with probability pcm, n >= 1 further calls at delays in [0.01, 2] s after the exogenous call; the law of
    n (poisson: 1 + Poisson(nu); geom: geometric with mean nmean; fixed: uniform on 1..nmax), the species of
    these calls (row cm_mix[i] of a mixing matrix) and the delay shape (exp, unif, beta) differ between
    datasets. Co-evoked calls are not responses to a call. (Delays are drawn before the times are rounded
    to the millisecond, so a recorded delay can differ from [0.01, 2] s by at most 1 ms.)
  * Vocal responses: every call (exogenous, co-evoked or itself a response) of species j evokes
    Poisson(A[i, j]) response calls of species i at delays drawn from the truncated Lomax density
        g_j(s) proportional to (1 + s / c_j)^(-(1 + gamma_j)),  0 <= s <= 600 s,
    with 2 <= c_j <= 20 s and 0.4 <= gamma_j <= 0.9. Calls after the end of the record are not recorded.
  * An UNRECORDED fourth species (index 3): its calls lie below the recorder's high-pass filter and are never
    recorded. They form a homogeneous Poisson process with rate mu_u per second, independent of everything
    else, are never evoked by a call, and each evokes Poisson(B[i]) calls of recorded species i at delays
    from the truncated Lomax density with (c_u, gamma_u) in the same ranges. Those calls are responses (to an
    unrecorded call) and evoke responses themselves by A.
    No call before time 0 exists (recorded or not).

Simulation uses the cluster representation, so every call carries its cause. Ground truth per dataset:
the generating 3 x 3 matrix A among the recorded species, its spectral radius, and the realised response
fraction (share of the recorded calls of each species that were evoked by an earlier call, recorded or not). Nothing is fitted; the oracle plays no part.
All randomness comes from fixed per-dataset seeds; with numpy 1.26.4 a run reproduces every file byte
for byte.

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
W_CM = 2.0
CM_MIN = 0.01
BURN = 3 * 3600.0


def _mix(d):
    """Row-stochastic co-evoked-species matrix with diagonal d."""
    o = (1.0 - d) / 2.0
    return [[d, o, o], [o, d, o], [o, o, d]]


# A: response matrix among the recorded species (rows: responding species, columns: evoking species); c, g:
# Lomax scale (s) and tail exponent per evoking species; m: exogenous base rate (per s); amp, peak: time-of-day
# shape; level: form, sd (log-sd of the level), tau (s); cm: co-evoked-call law; un: unrecorded species (rate
# mu per s, B[i] calls of species i evoked per unrecorded call, kernel c, g).
SPECS = {
    "dev/dataset_1": dict(seed=41, A=[[.30, .10, .00], [.10, .25, .05], [.00, .15, .30]], c=[4, 9, 6], g=[.5, .7, .6],
                          m=[.0013, .0012, .0013], amp=[.8, .6, .9], peak=[15, 16, 14],
                          level=dict(form="jump", sd=.6, tau=1800),
                          cm=dict(p=.30, law="poisson", nu=1.2, mix=_mix(.8), delay="exp", scale=.6),
                          un=dict(mu=.0015, B=[.6, .5, .7], c=6, g=.6)),
    "dev/dataset_2": dict(seed=42, A=[[.45, .05, .05], [.05, .40, .10], [.10, .05, .40]], c=[3, 7, 14], g=[.4, .6, .8],
                          m=[.0009, .0010, .0008], amp=[.5, .7, .4], peak=[16, 15, 17],
                          level=dict(form="logou", sd=.55, tau=2400),
                          cm=dict(p=.25, law="geom", nmean=2.0, mix=_mix(.7), delay="unif"),
                          un=dict(mu=.0012, B=[.8, .4, .6], c=10, g=.5)),
    "dev/dataset_3": dict(seed=43, A=[[.20, .20, .00], [.05, .10, .05], [.15, .10, .25]], c=[5, 3.5, 11], g=[.6, .45, .75],
                          m=[.0016, .0017, .0014], amp=[.9, .9, .7], peak=[14, 15, 16],
                          level=dict(form="semimarkov", sd=.65, tau=2000),
                          cm=dict(p=.35, law="fixed", nmax=4, mix=_mix(.85), delay="beta", a=2.0, b=3.0),
                          un=dict(mu=.0018, B=[.4, .7, .5], c=4, g=.75)),
    "hidden/dataset_1": dict(seed=4101, A=[[.35, .05, .10], [.10, .30, .00], [.05, .15, .25]], c=[3, 6, 4], g=[.5, .7, .6],
                             m=[.0011, .0010, .0012], amp=[.7, .5, .8], peak=[15, 14, 16],
                             level=dict(form="jump", sd=.6, tau=2700),
                             cm=dict(p=.30, law="poisson", nu=1.5, mix=_mix(.75), delay="exp", scale=.5),
                             un=dict(mu=.0015, B=[.7, .5, .8], c=5, g=.6)),
    "hidden/dataset_2": dict(seed=4102, A=[[.55, .05, .00], [.05, .45, .05], [.00, .05, .50]], c=[2.5, 5, 12], g=[.42, .6, .85],
                             m=[.0008, .0009, .0008], amp=[.4, .6, .5], peak=[17, 16, 15],
                             level=dict(form="logou", sd=.65, tau=3000),
                             cm=dict(p=.30, law="geom", nmean=2.5, mix=_mix(.8), delay="unif"),
                             un=dict(mu=.0014, B=[.6, .6, .6], c=15, g=.45)),
    "hidden/dataset_3": dict(seed=4103, A=[[.30, .15, .00], [.20, .35, .00], [.00, .00, .00]], c=[4, 3, 8], g=[.55, .45, .7],
                             m=[.0011, .0010, .0019], amp=[.9, .8, .6], peak=[14, 15, 13],
                             level=dict(form="semimarkov", sd=.6, tau=1600),
                             cm=dict(p=.35, law="fixed", nmax=3, mix=_mix(.6), delay="beta", a=3.0, b=2.0),
                             un=dict(mu=.0012, B=[.9, .6, .7], c=4, g=.7)),
    "hidden/dataset_4": dict(seed=4104, A=[[.15, .00, .05], [.05, .15, .00], [.00, .05, .20]], c=[5, 3, 7], g=[.6, .5, .7],
                             m=[.0021, .0018, .0023], amp=[.6, .6, .6], peak=[15, 15, 15],
                             level=dict(form="jump", sd=.55, tau=1500),
                             cm=dict(p=.40, law="poisson", nu=1.0, mix=_mix(.85), delay="exp", scale=.8),
                             un=dict(mu=.0018, B=[.5, .8, .4], c=8, g=.5)),
    "hidden/dataset_5": dict(seed=4105, A=[[.30, .10, .00], [.10, .25, .10], [.00, .15, .30]], c=[9, 2.5, 4], g=[.8, .45, .6],
                             m=[.0012, .0011, .0010], amp=[.3, .7, .9], peak=[12, 18, 15],
                             level=dict(form="logou", sd=.6, tau=2000),
                             cm=dict(p=.20, law="geom", nmean=1.8, mix=_mix(.6), delay="unif"),
                             un=dict(mu=.0010, B=[.8, .7, .9], c=3, g=.85)),
    "hidden/dataset_6": dict(seed=4106, A=[[.05, .40, .00], [.00, .05, .40], [.40, .00, .05]], c=[2.2, 6, 16], g=[.45, .65, .88],
                             m=[.0012, .0012, .0012], amp=[.8, .8, .8], peak=[16, 16, 16],
                             level=dict(form="semimarkov", sd=.7, tau=3600),
                             cm=dict(p=.30, law="fixed", nmax=5, mix=_mix(.8), delay="exp", scale=.4),
                             un=dict(mu=.0016, B=[.5, .6, .7], c=12, g=.55)),
}


def lomax_delays(rng, c, g, n):
    """n draws from the truncated Lomax density on [0, L_CUT] (inverse CDF)."""
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def shape(hour, amp, peak):
    return 1.0 + amp * np.cos(2.0 * np.pi * (hour - peak) / 24.0)


OU_CAP_SD = 7.0      # thinning bound of the log-OU level: log L <= 7 sd - sd^2 / 2 (asserted at every candidate)


def logou_exogenous(rng, sd, tau, m, amp, peak):
    """Exogenous call times of one species under the level exp(X(t) - sd^2/2), X a stationary Ornstein-Uhlenbeck
    process with standard deviation sd and correlation time tau, simulated exactly in continuous time. Candidate times
    come from a homogeneous Poisson process at the rate bound; X is drawn at every candidate time from its exact
    transition law given the previous candidate (X(t+h) | X(t) ~ N(a X(t), sd^2 (1 - a^2)), a = exp(-h/tau)), starting
    from N(0, sd^2) at time 0; a candidate is kept with probability intensity / bound (Lewis-Shedler thinning)."""
    cap = np.exp(OU_CAP_SD * sd - 0.5 * sd * sd)
    lam_max = cap * m * (1.0 + amp) * 1.0001
    n = rng.poisson(lam_max * T_END)
    x = np.sort(rng.uniform(0.0, T_END, n))
    z = rng.normal(0.0, 1.0, n)
    a = np.exp(-np.diff(np.concatenate([[0.0], x])) / tau)
    b = sd * np.sqrt(1.0 - a * a)
    y = np.empty(n)
    prev = sd * rng.normal()
    for k in range(n):
        prev = a[k] * prev + b[k] * z[k]
        y[k] = prev
    lv = np.exp(y - 0.5 * sd * sd)
    assert np.all(lv <= cap), "log-OU level above the thinning bound"
    lam = lv * m * shape((x % DAY) / 3600.0, amp, peak)
    keep = rng.uniform(0.0, 1.0, n) < lam / lam_max
    return x[keep]


def level_path(rng, lev):
    """Piecewise-constant level on [0, T_END) of the jump and semi-Markov forms: (breakpoints starting at 0, values),
    mean 1. The log-OU form is continuous and is simulated in logou_exogenous."""
    sd, tau, form = lev["sd"], lev["tau"], lev["form"]
    assert form in ("jump", "semimarkov"), form
    ts = [-BURN]
    while ts[-1] < T_END:
        ts.append(ts[-1] + (rng.exponential(tau) if form == "jump" else rng.gamma(3.0, tau / 3.0)))
    ts = np.asarray(ts[:-1])
    lv = np.exp(sd * rng.normal(0.0, 1.0, len(ts)) - 0.5 * sd * sd)
    first = np.searchsorted(ts, 0.0, side="right") - 1
    ts, lv = ts[first:].copy(), lv[first:]
    ts[0] = 0.0
    return ts, lv


def cm_count(rng, cm):
    if cm["law"] == "poisson":
        return 1 + int(rng.poisson(cm["nu"]))
    if cm["law"] == "geom":
        return int(rng.geometric(1.0 / cm["nmean"]))
    return int(rng.integers(1, cm["nmax"] + 1))


def cm_delays(rng, cm, n):
    if cm["delay"] == "exp":
        s = cm["scale"]; span = W_CM - CM_MIN
        u = rng.uniform(0.0, 1.0, n)
        x = -s * np.log(1.0 - u * (1.0 - np.exp(-span / s)))
    elif cm["delay"] == "unif":
        x = rng.uniform(0.0, W_CM - CM_MIN, n)
    else:
        x = (W_CM - CM_MIN) * rng.beta(cm["a"], cm["b"], n)
    return CM_MIN + x


def simulate(spec, rng):
    A = np.asarray(spec["A"], float)
    cm = spec["cm"]; un = spec["un"]
    # cause: 0 exogenous, 1 co-evoked, 2 response to a recorded call, 3 response to an unrecorded call
    times, species, cause = [], [], []
    for i in range(D):
        if spec["level"]["form"] == "logou":
            exo = logou_exogenous(rng, spec["level"]["sd"], spec["level"]["tau"], spec["m"][i], spec["amp"][i], spec["peak"][i])
        else:
            ts, lv = level_path(rng, spec["level"])
            lam_max = lv.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
            n = rng.poisson(lam_max * T_END)
            x = np.sort(rng.uniform(0.0, T_END, n))
            reg = np.searchsorted(ts, x, side="right") - 1
            lam = lv[reg] * spec["m"][i] * shape((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i])
            keep = rng.uniform(0.0, 1.0, n) < lam / lam_max
            exo = x[keep]
        for t0 in exo:
            times.append(t0); species.append(i); cause.append(0)
            if rng.uniform() < cm["p"]:
                nf = cm_count(rng, cm)
                regs = rng.choice(D, nf, p=cm["mix"][i])
                for r, dl in zip(regs, cm_delays(rng, cm, nf)):
                    if t0 + dl < T_END:
                        times.append(t0 + dl); species.append(int(r)); cause.append(1)
    tu = np.sort(rng.uniform(0.0, T_END, rng.poisson(un["mu"] * T_END)))
    for tk in tu:
        for i in range(D):
            nc = rng.poisson(un["B"][i])
            if nc:
                for dl in lomax_delays(rng, un["c"], un["g"], nc):
                    if tk + dl < T_END:
                        times.append(tk + dl); species.append(i); cause.append(3)
    frontier = list(range(len(times)))
    while frontier:
        nxt = []
        for k in frontier:
            j, tk = species[k], times[k]
            for i in range(D):
                nc = rng.poisson(A[i, j])
                if nc:
                    for dl in lomax_delays(rng, spec["c"][j], spec["g"][j], nc):
                        if tk + dl < T_END:
                            times.append(tk + dl); species.append(i); cause.append(2); nxt.append(len(times) - 1)
        frontier = nxt
    times = np.round(np.asarray(times), 3); species = np.asarray(species); cause = np.asarray(cause)
    order = np.lexsort((species, times))
    return times[order], species[order], cause[order], len(tu)


def truth_record(spec, times, species, cause, n_un):
    A = np.asarray(spec["A"], float)
    return {
        "response_matrix": A.tolist(),
        "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A)))),
        "response_fraction": [float((cause[species == i] >= 2).mean()) for i in range(D)],
        "coevoked_share": [float((cause[species == i] == 1).mean()) for i in range(D)],
        "unrecorded_child_share": [float((cause[species == i] == 3).mean()) for i in range(D)],
        "n_unrecorded_calls": int(n_un), "unrecorded": spec["un"],
        "n_calls": int(len(times)), "n_by_species": np.bincount(species, minlength=D).tolist(),
        "kernel": {"c": spec["c"], "gamma": spec["g"]}, "level": spec["level"], "coevoked": spec["cm"],
        "base_rate": spec["m"], "amp": spec["amp"], "peak": spec["peak"], "seed": spec["seed"],
    }


def write_dataset(folder, times, species, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        fh.write(f"{0.0:.3f},{T_END:.3f}\n")
    with open(folder / f"{prefix}calls.csv", "w", newline="\n") as fh:
        fh.write("time,species\n")
        for t, r in zip(times, species):
            fh.write(f"{t:.3f},{r}\n")


def run_one(name, out_dir, offset=0):
    """One specification with seed + 1000 * offset, written as a development-style folder with its truth."""
    spec = SPECS[name]
    times, species, cause, n_un = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out_dir)
    write_dataset(out, times, species)
    rec = truth_record(spec, times, species, cause, n_un)
    rec["seed_offset"] = offset
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    return rec


def main(out_dir, dev_truth_path=None):
    out_dir = Path(out_dir)
    hidden_truth, dev_truth = {}, {}
    for name, spec in SPECS.items():
        times, species, cause, n_un = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        if kind == "dev":
            write_dataset(out_dir / "environment" / "data" / ds, times, species)
            rec = dev_truth[ds] = truth_record(spec, times, species, cause, n_un)
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(out_dir / "tests" / "data" / ds, times, species, prefix="hidden_")
            rec = hidden_truth[ds] = truth_record(spec, times, species, cause, n_un)
        print(f"{name:18s} calls={rec['n_calls']:6d} rho={rec['spectral_radius']:.3f} "
              f"f={np.round(rec['response_fraction'], 3)} co={np.round(rec['coevoked_share'], 3)} "
              f"un={np.round(rec['unrecorded_child_share'], 3)}")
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
